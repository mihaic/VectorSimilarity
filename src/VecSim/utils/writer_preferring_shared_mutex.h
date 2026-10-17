/*
 * Copyright (c) 2006-Present, Redis Ltd.
 * All rights reserved.
 *
 * Licensed under your choice of the Redis Source Available License 2.0
 * (RSALv2); or (b) the Server Side Public License v1 (SSPLv1); or (c) the
 * GNU Affero General Public License v3 (AGPLv3).
 */

#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <shared_mutex>

/**
 * A shared mutex whose waiting writers hold back new readers, except readers that ask to go ahead.
 *
 * std::shared_mutex (glibc's default rwlock) prefers readers: a reader can always enter while a
 * writer waits, so under a steady stream of overlapping readers a writer never gets in. The tiered
 * flat buffer hits exactly that: queries hold it shared for a whole brute-force scan, and the jobs
 * that need it exclusively to drop ingested vectors starve, which keeps the buffer large and the
 * scans long.
 *
 * lock_shared() therefore waits while any writer is waiting (writer preference), so a writer waits
 * at most for the readers already inside. lock_shared_priority() skips that gate: it is for short
 * readers whose progress is what the waiting writer is batching up (the insert jobs copying a
 * vector out of the buffer before ingesting it), and which must not stall behind it.
 * try_lock_for() is the opportunistic counterpart for writers: it waits for a moment with no
 * reader inside without holding any reader back, so a writer whose work can wait does not pause
 * the readers until it decides, via lock(), that it is worth it.
 *
 * Not recursive: a thread holding it shared must not take it again. Meets the C++ SharedMutex
 * requirements, so std::lock_guard, std::unique_lock and std::shared_lock work with it unchanged.
 */
class WriterPreferringSharedMutex {
    std::shared_timed_mutex rwlock;
    std::mutex gate;
    std::condition_variable gate_open;
    size_t writers_waiting = 0;

public:
    WriterPreferringSharedMutex() = default;
    WriterPreferringSharedMutex(const WriterPreferringSharedMutex &) = delete;
    WriterPreferringSharedMutex &operator=(const WriterPreferringSharedMutex &) = delete;

    void lock() {
        {
            std::lock_guard<std::mutex> g(gate);
            writers_waiting++;
        }
        rwlock.lock();
        bool last_writer;
        {
            std::lock_guard<std::mutex> g(gate);
            last_writer = --writers_waiting == 0;
        }
        // Readers woken here still block on rwlock until unlock(), and enter right after.
        if (last_writer) {
            gate_open.notify_all();
        }
    }
    bool try_lock() { return rwlock.try_lock(); }
    // Exclusive access if no reader is inside within `timeout`; readers are not held back.
    template <class Rep, class Period>
    bool try_lock_for(const std::chrono::duration<Rep, Period> &timeout) {
        return rwlock.try_lock_for(timeout);
    }
    void unlock() { rwlock.unlock(); }

    void lock_shared() {
        {
            std::unique_lock<std::mutex> g(gate);
            gate_open.wait(g, [this] { return writers_waiting == 0; });
        }
        rwlock.lock_shared();
    }
    // Shared access that does not wait for pending writers.
    void lock_shared_priority() { rwlock.lock_shared(); }
    bool try_lock_shared() { return rwlock.try_lock_shared(); }
    void unlock_shared() { rwlock.unlock_shared(); }
};
