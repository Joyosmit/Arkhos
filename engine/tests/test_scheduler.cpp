#include "mvlm/block_manager.hpp"
#include "mvlm/scheduler.hpp"
#include "test_macros.hpp"

#include <iostream>
#include <memory>
#include <vector>

namespace {

void test_fcfs_and_budgets() {
    mvlm::BlockManager bm(/*num_blocks=*/16, 1, 1, 4, /*block_size=*/4, false);
    mvlm::Scheduler sched(bm, mvlm::SchedulerConfig{/*max_num_seqs=*/2, /*max_num_batched_tokens=*/5});

    auto s1 = std::make_shared<mvlm::Sequence>(1, std::vector<int32_t>{1, 2, 3, 4}, 4, 32, mvlm::SamplerConfig{});
    auto s2 = std::make_shared<mvlm::Sequence>(2, std::vector<int32_t>{5, 6, 7}, 4, 32, mvlm::SamplerConfig{});
    auto s3 = std::make_shared<mvlm::Sequence>(3, std::vector<int32_t>{8, 9}, 4, 32, mvlm::SamplerConfig{});

    sched.add_request(s1);
    sched.add_request(s2);
    sched.add_request(s3);

    // Budget = 5 tokens, max_num_seqs = 2: s1 gets 4 tokens, s2 gets 1 token, s3 stays waiting
    auto b1 = sched.schedule();
    CHECK(b1.size() == 2);
    CHECK(b1[0].seq->id == 1 && b1[0].num_tokens == 4);
    CHECK(b1[1].seq->id == 2 && b1[1].num_tokens == 1);
    CHECK(sched.num_running() == 2);
    CHECK(sched.num_waiting() == 1);

    // Simulate execution + early finish of s1
    for (uint32_t p = 0; p < 4; ++p) CHECK(bm.ensure_slot(s1->block_table, p));
    s1->num_computed_tokens = 4;
    CHECK(bm.ensure_slot(s2->block_table, 0));
    s2->num_computed_tokens = 1;

    sched.finish_sequence(s1, mvlm::FinishReason::STOP);
    CHECK(sched.num_running() == 1);

    // Next step: s2 gets its remaining 2 tokens AND s3 joins dynamically in the same batch!
    auto b2 = sched.schedule();
    CHECK(b2.size() == 2);
    CHECK(b2[0].seq->id == 2 && b2[0].num_tokens == 2);
    CHECK(b2[1].seq->id == 3 && b2[1].num_tokens == 2);
    CHECK(sched.num_waiting() == 0);

    sched.finish_sequence(s2, mvlm::FinishReason::STOP);
    sched.finish_sequence(s3, mvlm::FinishReason::STOP);
    CHECK(bm.stats().active_blocks == 0);
    CHECK(sched.metrics().completed_requests == 3);
}

void test_preemption_and_resumption() {
    // Only 2 physical blocks of size 4 -> two sequences can start (1 block each),
    // but when s1 needs a 2nd block (pos=4), s2 must be preempted!
    mvlm::BlockManager bm(/*num_blocks=*/2, 1, 1, 4, /*block_size=*/4, false);
    mvlm::Scheduler sched(bm, mvlm::SchedulerConfig{/*max_num_seqs=*/4, /*max_num_batched_tokens=*/16});

    auto s1 = std::make_shared<mvlm::Sequence>(1, std::vector<int32_t>{10, 11, 12, 13}, 4, 32, mvlm::SamplerConfig{});
    auto s2 = std::make_shared<mvlm::Sequence>(2, std::vector<int32_t>{20, 21, 22, 23}, 4, 32, mvlm::SamplerConfig{});
    sched.add_request(s1);
    sched.add_request(s2);

    // Step 1: both admitted, each uses 1 block (total 2/2 blocks used)
    auto b1 = sched.schedule();
    CHECK(b1.size() == 2);
    for (uint32_t p = 0; p < 4; ++p) {
        CHECK(bm.ensure_slot(s1->block_table, p));
        CHECK(bm.ensure_slot(s2->block_table, p));
    }
    s1->num_computed_tokens = 4;
    s2->num_computed_tokens = 4;
    s1->generated_ids.push_back(14);  // needs block 2 at pos=4
    s2->generated_ids.push_back(24);  // needs block 2 at pos=4
    CHECK(bm.stats().free_blocks == 0);

    // Step 2: s1 needs a block -> s2 is preempted and returned to waiting_!
    auto b2 = sched.schedule();
    CHECK(b2.size() == 1);
    CHECK(b2[0].seq->id == 1);
    CHECK(s2->state == mvlm::SeqState::PREEMPTED);
    CHECK(s2->num_computed_tokens == 0);
    CHECK(sched.metrics().preemptions == 1);
    CHECK(bm.stats().free_blocks == 1);

    // Allocate s1's 2nd block and finish s1 -> frees both blocks
    CHECK(bm.ensure_slot(s1->block_table, 4));
    s1->num_computed_tokens = 5;
    sched.finish_sequence(s1, mvlm::FinishReason::STOP);
    CHECK(bm.stats().free_blocks == 2);

    // Step 3: s2 resumes from waiting_ and recomputes its 5 tokens (4 prompt + 1 generated)
    auto b3 = sched.schedule();
    CHECK(b3.size() == 1);
    CHECK(b3[0].seq->id == 2);
    CHECK(b3[0].num_tokens == 5);
    for (uint32_t p = 0; p < 5; ++p) {
        CHECK(bm.ensure_slot(s2->block_table, p));
    }
    s2->num_computed_tokens = 5;
    sched.finish_sequence(s2, mvlm::FinishReason::STOP);

    CHECK(bm.stats().active_blocks == 0);
    CHECK(sched.metrics().completed_requests == 2);
    CHECK(sched.metrics().aborted_requests == 0);
}

void test_zero_block_pool_aborts_cleanly() {
    mvlm::BlockManager bm(/*num_blocks=*/0, 1, 1, 4, 4, false);
    mvlm::Scheduler sched(bm, mvlm::SchedulerConfig{4, 16});

    bool callback_fired = false;
    mvlm::FinishReason got_reason = mvlm::FinishReason::NONE;
    auto s = std::make_shared<mvlm::Sequence>(
        1, std::vector<int32_t>{1, 2}, 4, 32, mvlm::SamplerConfig{},
        [&](int32_t, const std::string&, bool finished, mvlm::FinishReason r) {
            if (finished) {
                callback_fired = true;
                got_reason = r;
            }
        });
    sched.add_request(s);
    auto b = sched.schedule();
    CHECK(b.empty());
    CHECK(callback_fired);
    CHECK(got_reason == mvlm::FinishReason::OOM_ABORT);
    CHECK(sched.metrics().aborted_requests == 1);
}

}  // namespace

int main() {
    test_fcfs_and_budgets();
    test_preemption_and_resumption();
    test_zero_block_pool_aborts_cleanly();
    std::cout << "test_scheduler: ALL PASSED\n";
    return 0;
}
