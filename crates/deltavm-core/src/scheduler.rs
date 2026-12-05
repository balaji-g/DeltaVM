// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;

use crate::types::{AgentId, TimescaleClass};

/// Latency-critical token generation work item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeJob {
    pub request_id: u64,
    pub agent_id: AgentId,
    pub num_tokens: u32,
}

/// Deadline-flexible fast-weight update or sleep-consolidation chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateJob {
    pub job_id: u64,
    pub agent_id: AgentId,
    pub timescale: TimescaleClass,
    pub chunk_tokens: u32,
    /// Logical tick by which this update should be scheduled to prevent starvation.
    pub deadline_tick: u64,
}

/// Configuration for the dual-queue co-execution scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Maximum number of decode requests combined into one batch step.
    pub max_decode_batch: usize,
    /// Maximum update chunk tokens allowed in a single co-scheduled tick.
    pub max_update_tokens_per_tick: u32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_decode_batch: 32,
            max_update_tokens_per_tick: 2048,
        }
    }
}

/// Decision emitted by [`DualQueueScheduler::next_step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduledWork {
    /// Run a priority decode batch (forward SGMV pass).
    DecodeBatch(Vec<DecodeJob>),
    /// Run a deadline-flexible weight-update chunk (online LaCT/LoRA or sleep pass).
    WeightUpdate(UpdateJob),
    /// Both queues are empty.
    Idle,
}

/// Dual-queue scheduler inspired by *Mutable Inference* (arXiv:2611.18523):
/// prioritizes latency-sensitive forward decode while guaranteeing bounded
/// progress for deadline-flexible weight updates during idle bubbles or at deadline.
#[derive(Debug)]
pub struct DualQueueScheduler {
    config: SchedulerConfig,
    decode_queue: VecDeque<DecodeJob>,
    update_queue: VecDeque<UpdateJob>,
    current_tick: u64,
}

impl DualQueueScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            decode_queue: VecDeque::new(),
            update_queue: VecDeque::new(),
            current_tick: 0,
        }
    }

    pub fn enqueue_decode(&mut self, job: DecodeJob) {
        self.decode_queue.push_back(job);
    }

    pub fn enqueue_update(&mut self, job: UpdateJob) {
        self.update_queue.push_back(job);
    }

    pub fn current_tick(&self) -> u64 {
        self.current_tick
    }

    pub fn pending_decodes(&self) -> usize {
        self.decode_queue.len()
    }

    pub fn pending_updates(&self) -> usize {
        self.update_queue.len()
    }

    /// Select the next GPU execution unit while protecting decode latency
    /// and preventing update starvation past `deadline_tick`.
    pub fn next_step(&mut self) -> ScheduledWork {
        self.current_tick += 1;

        // 1. Check if any update job has reached or passed its staleness deadline.
        if let Some(pos) = self
            .update_queue
            .iter()
            .position(|u| u.deadline_tick <= self.current_tick)
        {
            if let Some(job) = self.update_queue.remove(pos) {
                return ScheduledWork::WeightUpdate(self.cap_update_chunk(job));
            }
        }

        // 2. Otherwise, latency-critical decode always preempts background updates.
        if !self.decode_queue.is_empty() {
            let take = self.decode_queue.len().min(self.config.max_decode_batch);
            let mut batch = Vec::with_capacity(take);
            for _ in 0..take {
                if let Some(job) = self.decode_queue.pop_front() {
                    batch.push(job);
                }
            }
            return ScheduledWork::DecodeBatch(batch);
        }

        // 3. Idle bubble: dispatch pending online/sleep weight update.
        if let Some(job) = self.update_queue.pop_front() {
            return ScheduledWork::WeightUpdate(self.cap_update_chunk(job));
        }

        ScheduledWork::Idle
    }

    /// Splits oversized updates so no single step exceeds `max_update_tokens_per_tick`.
    fn cap_update_chunk(&mut self, mut job: UpdateJob) -> UpdateJob {
        let cap = self.config.max_update_tokens_per_tick;
        if job.chunk_tokens > cap {
            let remainder = UpdateJob {
                job_id: job.job_id,
                agent_id: job.agent_id,
                timescale: job.timescale,
                chunk_tokens: job.chunk_tokens - cap,
                deadline_tick: job.deadline_tick.saturating_add(1),
            };
            job.chunk_tokens = cap;
            self.update_queue.push_front(remainder);
        }
        job
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_preempts_updates_until_idle_or_deadline() {
        let mut sched = DualQueueScheduler::new(SchedulerConfig {
            max_decode_batch: 2,
            max_update_tokens_per_tick: 1024,
        });

        sched.enqueue_update(UpdateJob {
            job_id: 1,
            agent_id: AgentId(1),
            timescale: TimescaleClass::Slow,
            chunk_tokens: 512,
            deadline_tick: 3,
        });
        sched.enqueue_decode(DecodeJob {
            request_id: 10,
            agent_id: AgentId(1),
            num_tokens: 1,
        });
        sched.enqueue_decode(DecodeJob {
            request_id: 11,
            agent_id: AgentId(2),
            num_tokens: 1,
        });
        sched.enqueue_decode(DecodeJob {
            request_id: 12,
            agent_id: AgentId(3),
            num_tokens: 1,
        });

        // Tick 1: decode preempts update (batch size capped at 2).
        match sched.next_step() {
            ScheduledWork::DecodeBatch(b) => assert_eq!(b.len(), 2),
            other => panic!("expected DecodeBatch, got {other:?}"),
        }

        // Tick 2: remaining decode runs before deadline=3.
        match sched.next_step() {
            ScheduledWork::DecodeBatch(b) => assert_eq!(b.len(), 1),
            other => panic!("expected DecodeBatch, got {other:?}"),
        }

        // Tick 3: even if a new decode arrives, deadline=3 guarantees update runs.
        sched.enqueue_decode(DecodeJob {
            request_id: 13,
            agent_id: AgentId(4),
            num_tokens: 1,
        });
        match sched.next_step() {
            ScheduledWork::WeightUpdate(u) => {
                assert_eq!(u.job_id, 1);
                assert_eq!(u.chunk_tokens, 512);
            }
            other => panic!("expected WeightUpdate at deadline, got {other:?}"),
        }

        // Tick 4: queued decode resumes immediately.
        assert!(matches!(sched.next_step(), ScheduledWork::DecodeBatch(_)));
        assert_eq!(sched.next_step(), ScheduledWork::Idle);
    }

    #[test]
    fn oversized_update_is_chunked_to_protect_latency() {
        let mut sched = DualQueueScheduler::new(SchedulerConfig {
            max_decode_batch: 4,
            max_update_tokens_per_tick: 1024,
        });

        sched.enqueue_update(UpdateJob {
            job_id: 99,
            agent_id: AgentId(7),
            timescale: TimescaleClass::Fast,
            chunk_tokens: 2500,
            deadline_tick: 10,
        });

        let mut chunks = Vec::new();
        while let ScheduledWork::WeightUpdate(u) = sched.next_step() {
            chunks.push(u.chunk_tokens);
        }
        assert_eq!(chunks, vec![1024, 1024, 452]);
    }
}
