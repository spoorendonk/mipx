// A sampling profiler for one solver run, preloaded into it (#888). macOS on
// Apple silicon only: it reads a thread's instruction and cycle counts without
// root, which Instruments and perf cannot do there.
//
//   cc -O2 -dynamiclib -o profile_sampler.dylib profile_sampler.c
//   DYLD_INSERT_LIBRARIES=$PWD/profile_sampler.dylib MIPX_PROFILE=out ./mipx-solve ...
//
// Every MIPX_PROFILE_US microseconds (default 1000) a thread of its own signals
// the main thread, which appends a sample to out.samples: native 64-bit words
//   depth, instructions, cycles, link register, pc[depth]
// with the program counters innermost first and the counts those since the last
// sample (0 in the first). Only the main thread is sampled: run one thread.
//
// Seen on an M5 Pro: a thread that computes without system calls takes the
// signal about every 9 ms, whatever the period asked for.
//
// Not setitimer(ITIMER_PROF): macOS holds its signal back until the thread's
// next system call, so code that makes one took 95 % of the samples of a test
// where it has under 1 % of the time.
//
// out.images, written at exit, names each loaded image and its address; a run
// that is killed has none. run_mip_profile.py runs it and reads both files.

#if !defined(__APPLE__) || !defined(__arm64__)
#error "profile_sampler.c needs macOS on Apple silicon"
#endif

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ucontext.h>
#include <unistd.h>

enum { kMaxDepth = 256, kHeader = 4, kBufferWords = 1 << 17 };

// libsystem_kernel's: kind 1 fills {instructions, cycles} of the calling thread.
typedef int (*SelfCounts)(int kind, void* buffer, size_t size);

static SelfCounts self_counts;
static char out_path[1024];
static int out_fd = -1;
static uint64_t buffer[kBufferWords];
static size_t used;
static uint64_t last[2];  // the main thread's counts at the end of its last sample
static pthread_t sampled;
static pthread_t ticker;
static uint64_t interval;  // in mach_absolute_time's units
static atomic_bool stopping;

static void flush(void) {
    const char* p = (const char*)buffer;
    size_t left = used * sizeof(uint64_t);
    while (left > 0) {
        const ssize_t n = write(out_fd, p, left);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        p += n;
        left -= (size_t)n;
    }
    used = 0;
}

static void onSample(int sig, siginfo_t* info, void* context) {
    (void)sig;
    (void)info;
    if (!pthread_equal(pthread_self(), sampled)) {
        return;
    }
    const int saved_errno = errno;
    uint64_t now[2] = {0, 0};
    self_counts(1, now, sizeof(now));

    if (used + kHeader + kMaxDepth > kBufferWords) {
        flush();
    }
    const uintptr_t stack_top = (uintptr_t)pthread_get_stackaddr_np(sampled);
    const ucontext_t* uc = context;
    uint64_t* sample = buffer + used;
    uint64_t* pcs = sample + kHeader;
    uintptr_t frame = (uintptr_t)uc->uc_mcontext->__ss.__fp;
    uintptr_t below = (uintptr_t)uc->uc_mcontext->__ss.__sp;
    size_t depth = 0;
    pcs[depth++] = uc->uc_mcontext->__ss.__pc;
    while (depth < kMaxDepth && frame >= below && frame % 16 == 0 && frame + 16 <= stack_top) {
        const uintptr_t* link = (const uintptr_t*)frame;
        if (link[1] == 0) {
            break;
        }
        pcs[depth++] = link[1];
        below = frame + 16;
        frame = link[0];
    }

    sample[0] = depth;
    sample[1] = last[0] != 0 ? now[0] - last[0] : 0;
    sample[2] = last[0] != 0 ? now[1] - last[1] : 0;
    sample[3] = uc->uc_mcontext->__ss.__lr;
    used += kHeader + depth;
    self_counts(1, last, sizeof(last));  // again: the handler's own work is not the solver's
    errno = saved_errno;
}

static void* tick(void* unused) {
    (void)unused;
    uint64_t next = mach_absolute_time();
    while (!atomic_load(&stopping)) {
        next += interval;
        mach_wait_until(next);
        pthread_kill(sampled, SIGPROF);
        const uint64_t now = mach_absolute_time();
        next = next < now ? now : next;  // no burst to catch up after a suspend
    }
    return NULL;
}

static void fail(const char* what) {
    fprintf(stderr, "profile_sampler: %s\n", what);
    _exit(120);  // a run without its profile is no result
}

__attribute__((constructor)) static void start(void) {
    const char* prefix = getenv("MIPX_PROFILE");
    if (prefix == NULL) {
        return;
    }
    self_counts = (SelfCounts)dlsym(RTLD_DEFAULT, "thread_selfcounts");
    uint64_t probe[2] = {0, 0};
    if (self_counts == NULL || self_counts(1, probe, sizeof(probe)) != 0 || probe[0] == 0) {
        fail("no thread counters");
    }
    snprintf(out_path, sizeof(out_path), "%s.samples", prefix);
    out_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (out_fd < 0) {
        fail("cannot write the samples");
    }
    snprintf(out_path, sizeof(out_path), "%s.images", prefix);

    struct sigaction action;
    memset(&action, 0, sizeof(action));
    action.sa_sigaction = onSample;
    action.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&action.sa_mask);
    sigaction(SIGPROF, &action, NULL);
    const char* us = getenv("MIPX_PROFILE_US");
    const long period = us != NULL && atol(us) > 0 ? atol(us) : 1000;
    mach_timebase_info_data_t base;
    mach_timebase_info(&base);
    interval = (uint64_t)period * 1000 * base.denom / base.numer;

    sampled = pthread_self();
    sigset_t prof;
    sigset_t before;
    sigemptyset(&prof);
    sigaddset(&prof, SIGPROF);
    pthread_sigmask(SIG_BLOCK, &prof, &before);  // the ticker never takes a sample
    const int failed = pthread_create(&ticker, NULL, tick, NULL);
    pthread_sigmask(SIG_SETMASK, &before, NULL);
    if (failed) {
        fail("cannot start its thread");
    }
}

__attribute__((destructor)) static void stop(void) {
    if (out_fd < 0) {
        return;
    }
    atomic_store(&stopping, true);
    pthread_join(ticker, NULL);
    signal(SIGPROF, SIG_IGN);
    flush();
    close(out_fd);
    FILE* f = fopen(out_path, "w");
    if (f == NULL) {
        return;
    }
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        fprintf(f, "%#llx %s\n", (unsigned long long)(uintptr_t)_dyld_get_image_header(i),
                _dyld_get_image_name(i));
    }
    fclose(f);
}
