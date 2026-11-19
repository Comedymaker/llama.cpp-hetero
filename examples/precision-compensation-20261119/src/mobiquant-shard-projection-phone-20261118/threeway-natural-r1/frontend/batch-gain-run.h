#pragma once
#include "trajectory.h"
#include "../rescue-policy.h"

// Optional at source-tree creation time: the bridge is supplied by the HTP work.
#if __has_include("batch-draft-device.h")
#include "batch-draft-device.h"
#define BATCH_GAIN_HAS_HTP_BRIDGE 1
#else
#define BATCH_GAIN_HAS_HTP_BRIDGE 0
#endif

static double batch_gain_prior_ms(bool htp, int rows) {
    static const int sizes[] = {1, 4, 8, 16};
    // Planner146 saved full-action costs. 1..8 observed; 9..16 scaled
    // extrapolation, documented in initial-costs.json. Online EMA unchanged.
    #include "cpu-priors.h"
    static const double dsp[] = {114.489, 127.450, 139.594, 160.307};
    rows = std::max(1, std::min(16, rows));
    if (!htp) return planned_initial().enabled ? planned_initial().cpu[rows] : cpu[rows-1];
    const double * values = dsp;
    if (rows <= sizes[0]) return values[0];
    for (int i = 1; i != 4; ++i) if (rows <= sizes[i]) {
        const double t = double(rows - sizes[i - 1]) / double(sizes[i] - sizes[i - 1]);
        return values[i - 1] + t * (values[i] - values[i - 1]);
    }
    return values[3];
}

static int batch_gain_leaf_delta(int rows, int distinct_new_leaf_parents) {
    // The virtual root is not a leaf, hence it is deliberately absent here.
    return rows - distinct_new_leaf_parents;
}

static bool batch_gain_warm_unit_tests();
static bool batch_gain_unit_tests() {
    if(!batch_gain_warm_unit_tests())return false;
    if(planned_initial().enabled){
        for(int b=1;b<=16;++b)if(batch_gain_prior_ms(false,b)!=planned_initial().cpu[b])return false;
        return batch_gain_leaf_delta(4,0)==4&&batch_gain_leaf_delta(4,2)==2;
    }
    const double eps = 1e-9;
    return std::abs(batch_gain_prior_ms(false, 1) - 42.0935) < 1e-5 &&
            std::abs(batch_gain_prior_ms(false, 4) - 92.5765) < 1e-5 &&
            std::abs(batch_gain_prior_ms(false, 8) - 174.55) < 1e-5 &&
            std::abs(batch_gain_prior_ms(false, 16) - 337.754060) < 1e-5 &&
            std::abs(batch_gain_prior_ms(true, 1) - 114.489) < eps &&
            std::abs(batch_gain_prior_ms(true, 4) - 127.450) < eps &&
            std::abs(batch_gain_prior_ms(true, 8) - 139.594) < eps &&
            std::abs(batch_gain_prior_ms(true, 16) - 160.307) < eps &&
            std::abs(batch_gain_prior_ms(false, 2) - 52.976) < 1e-5 &&
            batch_gain_leaf_delta(4, 0) == 4 && batch_gain_leaf_delta(4, 1) == 3 &&
            batch_gain_leaf_delta(4, 2) == 2;
}

struct batch_gain_ema {
    double cpu_ratio[17] = {};
    double htp_ratio[17] = {};
    double cpu_shared_ratio=0;
    unsigned cpu_observations=0;
    int cpu_max_seen_width=0;
    bool warm=false;
    batch_gain_ema(){const char *p=std::getenv("G35_WARM_BATCH_COST");warm=p&&!std::strcmp(p,"1");}
    double estimate(bool htp, int rows, double transfer_prior) const {
        const double ratio = (htp ? htp_ratio[rows] : cpu_ratio[rows]);
        const double fallback=warm&&!htp&&cpu_observations>=3&&rows<=2*cpu_max_seen_width&&cpu_shared_ratio>0?cpu_shared_ratio:1.0;
        return batch_gain_prior_ms(htp, rows) * (ratio > 0 ? ratio : fallback) + (htp ? transfer_prior : 0.0);
    }
    void observe(bool htp, int rows, double forward) {
        double * ratio = htp ? htp_ratio : cpu_ratio;
        const double value = forward / std::max(0.001, batch_gain_prior_ms(htp, rows));
        ratio[rows] = ratio[rows] > 0 ? .8 * ratio[rows] + .2 * value : value;
        if(warm&&!htp&&std::isfinite(value)&&value>0) {
            // Warm only unobserved CPU widths; retain each width's own EMA.
            const double safe=std::max(.5,std::min(2.0,value));
            cpu_shared_ratio=cpu_shared_ratio>0?.8*cpu_shared_ratio+.2*safe:safe;
            ++cpu_observations;cpu_max_seen_width=std::max(cpu_max_seen_width,rows);
        }
    }
};

static bool batch_gain_warm_unit_tests() {
    batch_gain_ema a;a.warm=true;
    const double p1=batch_gain_prior_ms(false,1),p2=batch_gain_prior_ms(false,2),p4=batch_gain_prior_ms(false,4);
    if(std::abs(a.estimate(false,4,0)-p4)>1e-8)return false;
    a.observe(false,1,.5*p1);
    if(std::abs(a.estimate(false,2,0)-p2)>1e-8)return false;
    a.observe(false,1,.5*p1);a.observe(false,1,.5*p1);
    if(std::abs(a.estimate(false,2,0)-.5*p2)>1e-8)return false;
    a.observe(false,2,.8*p2);
    if(std::abs(a.estimate(false,2,0)-.8*p2)>1e-8)return false;
    if(std::abs(a.estimate(false,4,0)-.56*p4)>1e-8)return false;
    if(std::abs(a.estimate(true,4,7)-batch_gain_prior_ms(true,4)-7)>1e-8)return false;
    batch_gain_ema b;b.warm=false;b.observe(false,1,.5*p1);
    return std::abs(b.estimate(false,4,0)-p4)<1e-8;
}

static int run_batch_gain_tree(const options & opts, llama_context * early, tail_decoder & tail,
        const llama_vocab * vocab, int n_vocab, int n_embd, int n_prompt,
        llama_batch & early_batch, llama_batch & tail_batch, std::vector<float> early_logits,
        std::vector<float> target_logits, double prompt_early_ms, double prompt_tail_ms) {
    using timer = std::chrono::steady_clock;
    auto elapsed = [](timer::time_point start) { return std::chrono::duration<double, std::milli>(timer::now() - start).count(); };
    const char * mode = std::getenv("LLAMA_BATCH_GAIN");
    const bool hybrid = mode && !std::strcmp(mode, "hybrid");
    const char * rescue_env = std::getenv("LLAMA_GUIDE_RESCUE");
    const bool rescue_enabled = guidance && rescue_env && !std::strcmp(rescue_env, "1");
    trajectory_writer trajectory;
    if (guidance && guidance->record && !trajectory.open_new(std::getenv("EARLY_TRAJECTORY_PATH"), eog_mask)) {
        std::fprintf(stderr, "cannot create trajectory file (existing files are never overwritten)\n"); return 2;
    }
    gain_tree_cost cost{{}, opts.tree_verify_base_ms, opts.tree_node_ms, opts.tree_leaf_ms};
    std::fprintf(stderr,"batch initial source=%s legacy-fallback-base-ms=%.6f node-ms=%.6f leaf-ms=%.6f online-update=unchanged\n",planned_initial().enabled?"planner-exported-curve":"fallback",cost.base_ms,cost.node_ms,cost.leaf_ms);
    batch_gain_ema forwards;
#if BATCH_GAIN_HAS_HTP_BRIDGE
    batch_draft_htp bridge;
    bool bridge_ok = false;
    if (hybrid) {
        // Deliberately before the generation timer: bridge setup is not generation work.
        bridge_ok = bridge.init(opts.model, early, opts.exit_layer, opts.n_ctx, opts.n_batch,
                opts.n_ubatch, opts.tree_max_nodes + 1, opts.n_threads);
        if (!bridge_ok) { std::fprintf(stderr, "batch gain hybrid bridge initialization failed\n"); return 2; }
    }
#else
    if (hybrid) { std::fprintf(stderr, "batch gain hybrid requested but batch-draft-device.h is unavailable\n"); return 2; }
#endif
    double reliability = .9, draft_ms = 0, verify_ms = 0, correction_ms = 0, match_ms = 0, rollback_ms = 0;
    int feedback = 0, generated_count = 0, drafted = 0, accepted_total = 0, verifies = 0, bonus_count = 0, leaves_total = 0, gain_stops = 0, htp_count = 0, cpu_count = 0, htp_nodes = 0, cpu_nodes = 0, window_total = 0;
    double state_sync_ms = 0;
    int rescue_actions = 0, rescue_nodes = 0;
    double rescue_actual_ms = 0;
    std::string batch_hist;
    bool stop = false, pending = false;
    logits_dump diagnostic;
    if (!opts.logits_prefix.empty() && !diagnostic.open(opts.logits_prefix + ".gain", n_vocab)) return 2;
    std::vector<float> pending_hidden, pending_l7;
    std::vector<llama_token> generated;
    if (opts.tail_budget_prefetch) tail.reset_generation_read_stats();
    dynamic_generation_phase=true;
    if(dynamic_callback)dynamic_callback->start_generation();
    const auto start = timer::now();
    if (guidance) { guidance->head.reset_stats(); guidance->delta_calls = guidance->exit_calls = 0; guidance->delta_us = guidance->exit_us = 0; }
    std::fprintf(stderr, "layerskip: batch gain tree mode=%s, max-nodes=%d max-depth=%d top-k=%d; measured whole-batch priors enabled\n", mode, opts.tree_max_nodes, opts.draft_max, opts.tree_top_k);

    while (generated_count < opts.n_predict && !stop) {
        const int max_depth = std::min(opts.draft_max, opts.n_predict - generated_count);
        const llama_pos base = n_prompt + generated_count;
        if(diag_file){if(diag_replay){char t;int b,p;if(std::fscanf(diag_file," %c %d %d",&t,&b,&p)!=3||t!='R'||b!=base||p!=int(pending)){std::fprintf(stderr,"G35DIAG round mismatch\n");return 2;}}else std::fprintf(diag_file,"R %d %d\n",int(base),int(pending));}
        if (fixed_tree) {
            if (fixed_replay) {
                char tag; int b, p;
                if (std::fscanf(fixed_tree, " %c %d %d", &tag, &b, &p) != 3 ||
                    tag != 'R' || b != base || p != int(pending)) return 2;
            } else std::fprintf(fixed_tree, "R %d %d\n", int(base), int(pending));
        }
        if (opts.tail_budget_prefetch && !tail.start_graphless_budget_round()) return 2;
        std::vector<gain_tree_node> nodes; nodes.reserve(opts.tree_max_nodes);
        std::vector<std::vector<float>> node_gates, node_guidance;
        std::vector<gain_tree_candidate> frontier;
        std::vector<llama_token> root_candidates;
        auto add_frontier = [&](int parent, const std::vector<float> & logits) {
            std::vector<int> indices(n_vocab); for (int i = 0; i < n_vocab; ++i) indices[i] = i;
            std::partial_sort(indices.begin(), indices.begin() + opts.tree_top_k, indices.end(), [&](int a, int b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; });
            const double maximum = logits[indices[0]]; double mass = 0;
            for (int i = 0; i < opts.tree_top_k; ++i) mass += std::exp(logits[indices[i]] - maximum);
            auto & candidates = parent < 0 ? root_candidates : nodes[parent].candidates;
            for (int i = 0; i < opts.tree_top_k; ++i) {
                candidates.push_back(indices[i]);
                frontier.push_back({parent, indices[i], reliability * std::exp(logits[indices[i]] - maximum) / mass * (parent < 0 ? 1.0 : nodes[parent].probability)});
            }
        };
        auto phase = timer::now(); add_frontier(-1, early_logits);
        int leaves = 0; double gain = 1.0; int round_actions = 0, round_depth = 0;
        bool round_rescue = false;
        bool coverage_used=false;
        const char *coverage_env=std::getenv("G35_COVERAGE_RESCUE");
        const bool coverage_enabled=coverage_env&&!std::strcmp(coverage_env,"1");
        if(coverage_enabled&&rescue_enabled){std::fprintf(stderr,"G35COVER cannot stack with legacy rescue\n");return 2;}
        int rescue_proposed = 0;
        double rescue_budget = 0, rescue_rate = 0, rescue_current = 0, rescue_action_ms = 0;
        std::string round_hist, stop_reason = "frontier-exhausted";
        while (true) {
            int replay_choose=0;std::vector<std::pair<int,int>> replay_nodes;
            if(diag_replay || fixed_replay){FILE *actions=fixed_replay?fixed_tree:diag_file;char t;if(std::fscanf(actions," %c",&t)!=1)return 2;if(t=='E')break;if(t!='A'||std::fscanf(actions," %d",&replay_choose)!=1||replay_choose<1||replay_choose>16)return 2;for(int i=0;i<replay_choose;++i){int p,tok;if(std::fscanf(actions," %d %d",&p,&tok)!=2)return 2;replay_nodes.emplace_back(p,tok);}}
            if(!fixed_replay && (frontier.empty() || (int)nodes.size() >= opts.tree_max_nodes)){if(diag_replay)return 2;break;}
            // A stable order makes every prefix a ready, independent batch: no selected row
            // depends on the output produced by another selected row.
            std::stable_sort(frontier.begin(), frontier.end(), [](const gain_tree_candidate & a, const gain_tree_candidate & b) { return a.probability > b.probability; });
            const int capacity = std::min({16, (int)frontier.size(), opts.tree_max_nodes - (int)nodes.size()});
            const int rows = (int)nodes.size() + (pending ? 1 : 0);
            int choose = 0; bool choose_htp = false; double best_rate = -1, chosen_delta = 0, chosen_gain = 0; int chosen_leaves = leaves;
            for (int b = 1; b <= capacity; ++b) {
                double sum = 0; std::vector<int> unique_parents;
                for (int i = 0; i < b; ++i) { sum += frontier[i].probability; if (frontier[i].parent >= 0 && std::find(unique_parents.begin(), unique_parents.end(), frontier[i].parent) == unique_parents.end() && nodes[frontier[i].parent].children.empty()) unique_parents.push_back(frontier[i].parent); }
                // Each output row is a leaf, except that expanding a distinct current
                // leaf consumes that parent leaf.  The virtual root is not a leaf.
                const int next_leaves = leaves + batch_gain_leaf_delta(b, (int)unique_parents.size());
                for (int device = 0; device < (hybrid ? 2 : 1); ++device) {
                    const bool htp = device != 0;
                    if (htp && b < 8) continue;
                    double transfer_prior = 0;
#if BATCH_GAIN_HAS_HTP_BRIDGE
                    if (htp) transfer_prior = bridge.transfer_prior_ms;
#endif
                    const double delta = forwards.estimate(htp, b, transfer_prior) + std::max(0.0, cost.estimate(rows + b, next_leaves) - cost.estimate(rows, leaves));
                    const double rate = sum / std::max(.001, delta);
                    if (rate > best_rate) { best_rate = rate; choose = b; choose_htp = htp; chosen_delta = delta; chosen_gain = sum; chosen_leaves = next_leaves; }
                }
            }
            const double current_rate = gain / std::max(.001, elapsed(phase) + cost.estimate(rows, leaves));
            if (!diag_replay && !fixed_replay && !nodes.empty() && best_rate <= current_rate) {
                ++gain_stops;
                stop_reason = "marginal-rate<=current-gain-rate";
                if (rescue_enabled) {
                    const double tail_estimate = cost.estimate(rows, leaves);
                    rescue_budget = std::min(100.0, 0.10 * tail_estimate);
                    rescue_current = current_rate;
                    rescue_candidate best{};
                    double sum = 0;
                    std::vector<int> parents;
                    for (int b = 1; b <= std::min(4, capacity); ++b) {
                        sum += frontier[b-1].probability;
                        const int p = frontier[b-1].parent;
                        if (p >= 0 && nodes[p].children.empty() && std::find(parents.begin(), parents.end(), p) == parents.end()) parents.push_back(p);
                        const int next_leaves = leaves + batch_gain_leaf_delta(b, (int)parents.size());
                        const double next_tail = cost.estimate(rows+b, next_leaves);
                        const double cpu_estimate = forwards.estimate(false, b, 0);
                        if (!std::isfinite(next_tail) || !std::isfinite(tail_estimate) || !std::isfinite(cpu_estimate) || cpu_estimate < 0) continue;
                        const double delta = cpu_estimate + std::max(0.0, next_tail - tail_estimate);
                        const rescue_candidate candidate{b, delta, sum / std::max(.001, delta), sum};
                        if (rescue_eligible(rescue_enabled, round_rescue, capacity, tail_estimate, current_rate, candidate) &&
                            (!best.nodes || rescue_prefer(candidate, best))) {
                            best = candidate; chosen_leaves = next_leaves;
                        }
                    }
                    if (best.nodes) {
                        round_rescue = true; rescue_proposed = best.nodes; rescue_rate = best.rate;
                        choose = best.nodes; choose_htp = false; best_rate = best.rate;
                        chosen_delta = best.cost; chosen_gain = best.covered;
                    }
                }
                bool coverage_action=false;
                if(!round_rescue&&coverage_enabled&&!coverage_used) {
                    coverage_used=true;
                    const double estimate=cost.estimate(rows,leaves);
                    const double budget=std::min(50.0,0.05*estimate);
                    int cb=0,cleaves=leaves;double cg=0,cd=0;
                    double sum=0;std::vector<int> parents;
                    for(int b=1;b<=std::min(4,capacity);++b) {
                        sum+=frontier[b-1].probability;int p=frontier[b-1].parent;
                        if(p>=0&&nodes[p].children.empty()&&std::find(parents.begin(),parents.end(),p)==parents.end())parents.push_back(p);
                        const int nl=leaves+batch_gain_leaf_delta(b,(int)parents.size());
                        const double delta=forwards.estimate(false,b,0)+std::max(0.0,cost.estimate(rows+b,nl)-estimate);
                        if(std::isfinite(estimate)&&estimate>0&&std::isfinite(current_rate)&&current_rate>0&&std::isfinite(delta)&&delta>=0&&delta<=budget&&sum/std::max(.001,delta)>=.5*current_rate&&(sum>cg||(sum==cg&&cb&&delta<cd))) {cb=b;cg=sum;cd=delta;cleaves=nl;}
                    }
                    if(cb) {
                        coverage_used=true;coverage_action=true;choose=cb;choose_htp=false;
                        chosen_gain=cg;chosen_delta=cd;chosen_leaves=cleaves;
                        stop_reason="bounded-coverage-extension";
                        std::fprintf(stderr,"G35COVER nodes_before=%zu add=%d estimated_ms=%.6f budget_ms=%.6f probability=%.9f rate_floor=%.9f\n",nodes.size(),cb,cd,budget,cg,.5*current_rate);
                    }
                }
                if (!round_rescue&&!coverage_action) break;
            }
            if(diag_replay){if(replay_choose>capacity)return 2;choose=replay_choose;choose_htp=false;chosen_gain=0;std::vector<int> parents;for(int i=0;i<choose;++i){auto it=std::find_if(frontier.begin()+i,frontier.end(),[&](const gain_tree_candidate &c){return c.parent==replay_nodes[i].first&&c.token==replay_nodes[i].second;});if(it==frontier.end()){std::fprintf(stderr,"G35DIAG action parent/token mismatch\n");return 2;}std::iter_swap(frontier.begin()+i,it);chosen_gain+=frontier[i].probability;int p=frontier[i].parent;if(p>=0&&nodes[p].children.empty()&&std::find(parents.begin(),parents.end(),p)==parents.end())parents.push_back(p);}chosen_leaves=leaves+batch_gain_leaf_delta(choose,(int)parents.size());}

            if (fixed_replay) {
                if (replay_choose > opts.tree_max_nodes - int(nodes.size())) return 2;
                choose = replay_choose;
                choose_htp = false;
                chosen_gain = 0;
                std::vector<int> parents;
                for (int i = 0; i < choose; ++i) {
                    auto [p, tok] = replay_nodes[i];
                    if (p < -1 || p >= int(nodes.size()) || tok < 0 || tok >= n_vocab ||
                        (p >= 0 && nodes[p].depth + 1 >= opts.draft_max) ||
                        std::find(replay_nodes.begin(), replay_nodes.begin()+i, replay_nodes[i]) != replay_nodes.begin()+i ||
                        std::any_of(nodes.begin(), nodes.end(), [&](const auto &n){return n.parent==p && n.token==tok;})) return 2;
                    auto it = std::find_if(frontier.begin()+i, frontier.end(), [&](const auto &c){return c.parent==p && c.token==tok;});
                    if (it == frontier.end()) {
                        frontier.push_back({p,tok,0.});
                        it = frontier.end()-1;
                    }
                    std::iter_swap(frontier.begin()+i,it);
                    chosen_gain += frontier[i].probability;
                    if (p>=0 && nodes[p].children.empty() && std::find(parents.begin(),parents.end(),p)==parents.end()) parents.push_back(p);
                }
                chosen_leaves = leaves + batch_gain_leaf_delta(choose, int(parents.size()));
            }
            if (!choose) return 2; // at least one action is always selected for an empty tree.
            std::vector<gain_tree_candidate> selected(frontier.begin(), frontier.begin() + choose);
            if(diag_file&&!diag_replay){if(choose_htp)return 2;std::fprintf(diag_file,"A %d",choose);for(auto &c:selected)std::fprintf(diag_file," %d %d",c.parent,c.token);std::fprintf(diag_file,"\n");}

            if (fixed_tree && !fixed_replay) {
                if (choose_htp) return 2;
                std::fprintf(fixed_tree,"A %d",choose);
                for (const auto &c:selected) std::fprintf(fixed_tree," %d %d",c.parent,c.token);
                std::fprintf(fixed_tree,"\n");
            }
            frontier.erase(frontier.begin(), frontier.begin() + choose);
            const auto action_start = timer::now();
            early_batch.n_tokens = 0;
            const int first = (int)nodes.size();
            for (int i = 0; i < choose; ++i) {
                const int depth = selected[i].parent < 0 ? 0 : nodes[selected[i].parent].depth + 1;
                const llama_seq_id seq = first + i + 1;
                if (!llama_memory_seq_rm(llama_get_memory(early), seq, -1, -1)) return 2;
                llama_memory_seq_cp(llama_get_memory(early), selected[i].parent < 0 ? 0 : selected[i].parent + 1, seq, -1, -1);
                batch_add_token_seqs(early_batch, selected[i].token, base + depth, seq, -1, true);
            }
            if (early_batch.n_tokens != choose) return 2;
            double forward_ms = 0, transfer_ms = 0;
            std::vector<std::vector<float>> htp_logits, htp_hidden;
            const auto forward_start = timer::now();
            if (choose_htp) {
#if BATCH_GAIN_HAS_HTP_BRIDGE
                if (!bridge.decode(early, early_batch, n_vocab, n_embd, htp_logits, htp_hidden, transfer_ms, forward_ms)) return 2;
#else
                return 2;
#endif
            } else if (guided_early_decode(early, early_batch) != 0) { std::fprintf(stderr, "batch gain CPU decode failed\n"); return 2; }
            // Copy every row before appending nodes; batch output pointers are transient.
            const float * hidden = choose_htp ? nullptr : llama_get_embeddings_layer_inp(early, opts.exit_layer);
            if (!choose_htp && !hidden) return 2;
            const float *l7 = gate35_enabled() ? llama_get_embeddings_layer_inp(early, 7) : nullptr;
            if (gate35_enabled() && (choose_htp || !l7)) return 2;
            if (guidance && guidance->record && (choose_htp || guidance->last_gate.size() != size_t(choose)*GuidedHead::F || guidance->last_guidance.size() != GuidedHead::H)) return 2;
            for (int i = 0; i < choose; ++i) {
                const int depth = selected[i].parent < 0 ? 0 : nodes[selected[i].parent].depth + 1;
                gain_tree_node node{selected[i].parent, depth, selected[i].token, selected[i].probability, {}, {}, {}, {}};
                if (choose_htp) {
                    if ((int)htp_logits.size() != choose || (int)htp_hidden.size() != choose || (int)htp_logits[i].size() != n_vocab || (int)htp_hidden[i].size() != n_embd) return 2;
                    node.logits = std::move(htp_logits[i]); node.hidden = std::move(htp_hidden[i]);
                } else {
                    if (!copy_logits(early, i, n_vocab, node.logits)) return 2;
                    node.hidden.assign(hidden + (size_t)i * n_embd, hidden + (size_t)(i + 1) * n_embd);
                    if (gate35_enabled()) node.gate35_l7.assign(l7 + size_t(i) * n_embd, l7 + size_t(i + 1) * n_embd);
                }
                nodes.push_back(std::move(node));
                if (guidance && guidance->record) {
                    const auto first_gate = guidance->last_gate.begin() + size_t(i)*GuidedHead::F;
                    node_gates.emplace_back(first_gate, first_gate + GuidedHead::F);
                    node_guidance.push_back(guidance->last_guidance);
                }
            }
            // CPU's public timing includes the synchronized hidden/logit copies and
            // node materialization.  add_frontier remains part of action_ms below.
            if (!choose_htp) forward_ms = elapsed(forward_start);
            for (int i = 0; i < choose; ++i) if (selected[i].parent >= 0) nodes[selected[i].parent].children.push_back(first + i);
            for (int i = 0; i < choose; ++i) { const int index = first + i; round_depth = std::max(round_depth, nodes[index].depth + 1); if (nodes[index].depth + 1 < max_depth && (opts.ignore_eos || !llama_vocab_is_eog(vocab, nodes[index].token))) add_frontier(index, nodes[index].logits); }
            const double action_ms = elapsed(action_start);
            // CPU's measured whole action deliberately includes KV cloning, batch setup,
            // output copies and node materialization.  HTP keeps forward and handoff
            // measurements separate because transfer is accounted as its own term.
            if(forwards.warm)std::fprintf(stderr,"G35WARM width=%d own_ratio=%.6f shared_ratio=%.6f observations=%u predicted_cpu_ms=%.6f actual_action_ms=%.6f\n",choose,forwards.cpu_ratio[choose],forwards.cpu_shared_ratio,forwards.cpu_observations,forwards.estimate(false,choose,0),action_ms);
            forwards.observe(choose_htp, choose, choose_htp ? std::max(.001, action_ms - transfer_ms) : action_ms);
            if (choose_htp) {
                ++htp_count; htp_nodes += choose; state_sync_ms += transfer_ms;
#if BATCH_GAIN_HAS_HTP_BRIDGE
                // bridge.decode() already updates its real-transfer EMA once.
#endif
            } else { ++cpu_count; cpu_nodes += choose; }
            leaves = chosen_leaves; gain += chosen_gain; ++round_actions;
            if (!round_hist.empty()) round_hist += ",";
            round_hist += (choose_htp ? "h" : "c") + std::to_string(choose);
            if (!batch_hist.empty()) batch_hist += ",";
            batch_hist += (choose_htp ? "h" : "c") + std::to_string(choose);
            std::fprintf(stderr, "batch gain action=%d b=%d device=%s gain=%.6f marginal-rate=%.8f measured-forward-ms=%.3f transfer-ms=%.3f total-ms=%.3f predicted-delta-ms=%.3f\n", round_actions, choose, choose_htp ? "htp" : "cpu", chosen_gain, best_rate, forward_ms, transfer_ms, action_ms, chosen_delta);
            if (round_rescue) {
                ++rescue_actions; rescue_nodes += choose; rescue_actual_ms += action_ms; rescue_action_ms = action_ms;
                stop_reason = "bounded-rescue";
                break;
            }
        }

        if (fixed_tree && !fixed_replay) std::fprintf(fixed_tree,"E\n");
        if(diag_file&&!diag_replay)std::fprintf(diag_file,"E\n");
        if (!round_rescue && !frontier.empty() && (int)nodes.size() >= opts.tree_max_nodes) stop_reason = "capacity";
        draft_ms += elapsed(phase); phase = timer::now();
        for (int i = 0; i < (int)nodes.size(); ++i) { if (!tail.memory_seq_rm(i + 1, -1, -1)) return 2; tail.memory_seq_cp(0, i + 1, -1, -1); }
        tail_batch.n_tokens = 0;
        if (gate35_enabled()) tail.gate35_l7_rows.clear();
        if (pending) { std::vector<llama_seq_id> ids{0}; for (int i = 0; i < (int)nodes.size(); ++i) ids.push_back(i + 1); batch_add_embd_seq_list(tail_batch, pending_hidden.data(), n_embd, base - 1, ids, true); }
        if (gate35_enabled() && pending) tail.gate35_l7_rows.insert(tail.gate35_l7_rows.end(), pending_l7.begin(), pending_l7.end());
        const int row_offset = pending ? 1 : 0;
        for (int i = 0; i < (int)nodes.size(); ++i) { std::vector<llama_seq_id> descendants; for (int j = i; j < (int)nodes.size(); ++j) { int ancestor = j; while (ancestor >= 0 && ancestor != i) ancestor = nodes[ancestor].parent; if (ancestor == i) descendants.push_back(j + 1); } batch_add_embd_seq_list(tail_batch, nodes[i].hidden.data(), n_embd, base + nodes[i].depth, descendants, true); }
        if (gate35_enabled()) for (const auto &node : nodes) tail.gate35_l7_rows.insert(tail.gate35_l7_rows.end(), node.gate35_l7.begin(), node.gate35_l7.end());
        if (tail_batch.n_tokens != (int)nodes.size() + row_offset) return 2;
        if(diag_file){if(pending)std::fprintf(stderr,"G35DIAG tree_row=0 pending=1 token=%d position=%d\n",generated.empty()?-1:int(generated.back()),int(base-1));for(int i=0;i<(int)nodes.size();++i){std::fprintf(stderr,"G35DIAG tree_row=%d parent=%d token=%d depth=%d position=%d ancestry=",i+row_offset,nodes[i].parent,nodes[i].token,nodes[i].depth,int(base+nodes[i].depth));for(int a=i;a>=0;a=nodes[a].parent)std::fprintf(stderr,"%d,",a);std::fprintf(stderr,"\n");}}
        if (std::getenv("LLAMA_ARQ2R_DIR")) {
            size_t released=0;
            for(auto &node:nodes) { released+=node.logits.capacity()*sizeof(float); std::vector<float>().swap(node.logits); }
            std::fprintf(stderr,"ARQ2R_TEMP released=tree_logits capacity_bytes=%zu nodes=%zu\n",released,nodes.size());
            if (!guidance) {
                size_t hidden_bytes=0;
                for(auto &node:nodes) {
                    hidden_bytes+=(node.hidden.capacity()+node.gate35_l7.capacity())*sizeof(float);
                    std::vector<float>().swap(node.hidden);
                    std::vector<float>().swap(node.gate35_l7);
                }
                const size_t frontier_bytes=frontier.capacity()*sizeof(gain_tree_candidate);
                std::vector<gain_tree_candidate>().swap(frontier);
                std::fprintf(stderr,"ARQ2R_TEMP released=tree_hidden_l7_frontier capacity_bytes=%zu nodes=%zu\n",hidden_bytes+frontier_bytes,nodes.size());
            }
        }
        if (std::getenv("LLAMA_ARQ2R_DIR")) {
            // Node logits, hidden states, L7 router inputs and the pending row
            // have all been copied; retain only KV/model state across Tail.
            llama_release_compute(early);
            std::fprintf(stderr,"ARQ2R_EARLY_WORKSPACE released phase=verify before=tail KV_preserved=1\n");
        }
        if (opts.tail_budget_prefetch && !tail.bind_graphless_budget_layout(tail_batch)) return 2;
        if (!tail.decode(tail_batch)) return 2;
        if (tail.capture_features() && !tail.guidance_feature_rows(tail_batch.n_tokens)) return 2;
        std::vector<std::vector<float>> verified(tail_batch.n_tokens); for (int row = 0; row < tail_batch.n_tokens; ++row) if (!tail.copy_logits(row, verified[row])) return 2;
        for(int row=0;row<tail_batch.n_tokens;++row){std::fprintf(stderr,"G35DIAG logits_row=%d\n",row);diag_rows("logits",32,verified[row].data(),1,n_vocab);}


        const double tail_ms = elapsed(phase); verify_ms += tail_ms;
        if(fixed_tree) {
            if(fixed_replay) {
                char tag; int count;
                if(std::fscanf(fixed_tree," %c %d",&tag,&count)!=2 || tag!='T' || count!=tail_batch.n_tokens)return 2;
                int mismatches=0;
                for(int row=0;row<count;++row){int recorded;if(std::fscanf(fixed_tree," %d",&recorded)!=1 || recorded<0 || recorded>=n_vocab)return 2;
                    int observed=argmax_token(verified[row].data(),n_vocab); if(recorded!=observed){++mismatches;std::fprintf(stderr,"ZXFIX target row=%d recorded=%d observed=%d\n",row,recorded,observed);}}
                std::fprintf(stderr,"ZXFIX target rows=%d mismatches=%d\n",count,mismatches);
                if(mismatches)return 2;
            } else {
                if(std::fprintf(fixed_tree,"T %d",tail_batch.n_tokens)<0)return 2;
                for(int row=0;row<tail_batch.n_tokens;++row)if(std::fprintf(fixed_tree," %d",argmax_token(verified[row].data(),n_vocab))<0)return 2;
                if(std::fprintf(fixed_tree,"\n")<0)return 2;
            }
        }
        if (fixed_tree) {
            // Stable across numeric variants: ID, tree depth, position and sequence membership.
            uint64_t signature=14695981039346656037ull;
            const auto fold=[&](int v){signature=(signature ^ uint32_t(v))*1099511628211ull;};
            for (int row=0;row<tail_batch.n_tokens;++row) {
                fold(row<row_offset ? (generated.empty() ? -1 : generated.back()) : nodes[row-row_offset].token);
                fold(tail_batch.pos[row]); fold(tail_batch.n_seq_id[row]);
                for(int i=0;i<tail_batch.n_seq_id[row];++i)fold(tail_batch.seq_id[row][i]);
            }
            std::fprintf(stderr,"ZXFIX round=%d rows=%d hash=%016llx tail_ms=%.6f\n",
                         verifies+1,tail_batch.n_tokens,(unsigned long long)signature,tail_ms);
        }
        std::fprintf(stderr,"tree verify cost feedback rows=%d leaves=%d predicted-ms=%.6f actual-ms=%.6f prior-samples=%zu\n",tail_batch.n_tokens,leaves,cost.estimate(tail_batch.n_tokens,leaves),tail_ms,cost.samples.size());
        cost.observe(tail_batch.n_tokens, leaves, tail_ms); ++verifies; drafted += (int)nodes.size(); leaves_total += leaves;
        const bool was_pending = pending;
        window_total += round_depth;
        phase = timer::now(); std::vector<float> current = pending ? verified[0] : target_logits; const std::vector<float> root_teacher = guidance && guidance->record ? current : std::vector<float>(); pending = false; int parent = -1, accepted = 0; bool leaf_end = false;
        std::vector<bool> accepted_path(nodes.size(), false); bool rejected = false;

        int fixed_next=-1;
        if (fixed_replay) {
            char tag; int count, terminal;
            if (std::fscanf(fixed_tree," %c %d %d %d",&tag,&count,&terminal,&fixed_next)!=4 ||
                tag!='V'||count<0||count>int(nodes.size())||terminal<-1||terminal>=int(nodes.size())||
                fixed_next<0||fixed_next>=n_vocab||count>opts.n_predict-generated_count) return 2;
            std::vector<int> path;
            for (int i=terminal; i>=0; i=nodes[i].parent) path.push_back(i);
            if (int(path.size())!=count) return 2;
            int disagreements=0;
            for (auto i=path.rbegin();i!=path.rend();++i) {
                const auto token=nodes[*i].token;
                disagreements += argmax_token(current.data(),n_vocab)!=token;
                print_token(vocab,token); generated.push_back(token); ++generated_count;
                ++accepted; parent=*i; accepted_path[parent]=true; current=verified[parent+row_offset];
                if (!opts.ignore_eos && llama_vocab_is_eog(vocab,token)) stop=true;
            }
            const int native_next=argmax_token(current.data(),n_vocab);
            if(disagreements || native_next!=fixed_next) return 2;
            leaf_end=parent>=0 && nodes[parent].children.empty();
            std::fprintf(stderr,"ZXFIX choice round=%d path_disagreements=%d replay_next=%d observed_next=%d\n",
                         verifies,disagreements,fixed_next,native_next);
        } else while (generated_count < opts.n_predict) { const llama_token expected = argmax_token(current.data(), n_vocab); if (!opts.logits_prefix.empty() && !diagnostic.write(vocab, current.data(), n_vocab, generated_count, n_prompt + generated_count)) return 2; const auto & candidates = parent < 0 ? root_candidates : nodes[parent].candidates; if (!candidates.empty()) { const bool hit = std::find(candidates.begin(), candidates.end(), expected) != candidates.end(); reliability = .98 * reliability + .02 * (hit ? 1.0 : 0.0); ++feedback; } int child = -1; for (int i = 0; i < (int)nodes.size(); ++i) if (nodes[i].parent == parent && nodes[i].token == expected) { child = i; break; } if (child < 0) { rejected = true; leaf_end = parent >= 0 && nodes[parent].children.empty(); break; } print_token(vocab, expected); generated.push_back(expected); ++generated_count; ++accepted; parent = child; accepted_path[child] = true; current = verified[child + row_offset]; if (!opts.ignore_eos && llama_vocab_is_eog(vocab, expected)) { stop = true; break; } }
        if (guidance && guidance->record) {
            int32_t root_meta[9] = {verifies, -1, -1, -1, base-1, 1, int(rejected && parent < 0), 1, guidance->root_token};
            if (node_gates.size()!=nodes.size() || node_guidance.size()!=nodes.size() || !trajectory.write_record(root_meta, guidance->root_h, guidance->root_gate, guidance->root_guidance, root_teacher)) return 2;
            for (int i=0; i<(int)nodes.size(); ++i) {
                int32_t meta[9] = {verifies, i, nodes[i].parent, nodes[i].depth, base+nodes[i].depth, int(accepted_path[i]), int(rejected && parent==i), 0, nodes[i].token};
                if (!trajectory.write_record(meta, nodes[i].hidden, node_gates[i], node_guidance[i], verified[i+row_offset])) return 2;
            }
        }

        if (fixed_tree && !fixed_replay)
            std::fprintf(fixed_tree,"V %d %d %d\n",accepted,parent,argmax_token(current.data(),n_vocab));
        accepted_total += accepted; target_logits = current; match_ms += elapsed(phase);
        if(diag_file){int next=argmax_token(current.data(),n_vocab);if(diag_replay){char t;int a,p,x;if(std::fscanf(diag_file," %c %d %d %d",&t,&a,&p,&x)!=4||t!='V'||a!=accepted||p!=parent||x!=next){std::fprintf(stderr,"G35DIAG acceptance mismatch\n");return 2;}}else std::fprintf(diag_file,"V %d %d %d\n",accepted,parent,next);}
        if (guidance && (parent >= 0 || was_pending)) {
            const int row = parent >= 0 ? parent + row_offset : 0;
            std::vector<float> mid, deep;
            const float * g = guidance->head.multifeature() ? nullptr : llama_get_embeddings_ith(tail.contexts.back(), row);
            const float * shallow = parent >= 0 ? nodes[parent].hidden.data() : pending_hidden.data();
            const bool ok = guidance->head.multifeature() ?
                (tail.copy_guidance_features(row, mid, deep) &&
                 tail.log_guidance_row("verify",row,parent,row_offset,parent >= 0 ? base + nodes[parent].depth : base - 1,shallow,mid,deep) &&
                 guidance->head.begin_round_features(shallow, mid.data(), deep.data(), n_embd)) :
                (g && guidance->head.begin_round(g, n_embd));
            if (!ok) { std::fprintf(stderr, "missing or invalid verified Target hidden row %d\n", row); return 2; }
        }
        std::fprintf(stderr, "batch gain round=%d actions=%d nodes=%zu leaves=%d depth=%d batchhist=%s stop-reason=%s accepted=%d gain=%.3f verify-ms=%.3f reliability=%.3f htp-actions=%d\n", verifies, round_actions, nodes.size(), leaves, round_depth, round_hist.c_str(), stop_reason.c_str(), accepted, gain, tail_ms, reliability, htp_count);
        if (rescue_enabled) std::fprintf(stderr, "batch rescue round=%d used=%d proposed-nodes=%d budget-ms=%.3f marginal-rate=%.8f current-rate=%.8f actual-action-ms=%.3f\n", verifies, int(round_rescue), rescue_proposed, rescue_budget, rescue_rate, rescue_current, rescue_action_ms);
        if (stop || generated_count >= opts.n_predict) break;
        phase = timer::now(); const llama_seq_id active = parent < 0 ? 0 : parent + 1; const llama_pos next_pos = base + accepted;
        if (!llama_memory_seq_rm(llama_get_memory(early), active, next_pos, -1) || !tail.memory_seq_rm(active, next_pos, -1)) return 2;
        if (active != 0) { llama_memory_seq_keep(llama_get_memory(early), active); llama_memory_seq_cp(llama_get_memory(early), active, 0, -1, -1); tail.memory_seq_keep(active); tail.memory_seq_cp(active, 0, -1, -1); }
        llama_memory_seq_keep(llama_get_memory(early), 0); tail.memory_seq_keep(0); rollback_ms += elapsed(phase); phase = timer::now();
        const llama_token fallback = fixed_replay ? fixed_next : argmax_token(target_logits.data(), n_vocab); if (leaf_end) ++bonus_count; print_token(vocab, fallback); generated.push_back(fallback); ++generated_count;
        if ((!opts.ignore_eos && llama_vocab_is_eog(vocab, fallback)) || generated_count >= opts.n_predict) stop = true;
        else { early_batch.n_tokens = 0; batch_add_token(early_batch, fallback, next_pos, true); if (guided_early_decode(early, early_batch) != 0 || !copy_logits(early, -1, n_vocab, early_logits)) return 2; const float * hidden = llama_get_embeddings_layer_inp(early, opts.exit_layer); if (!hidden) return 2; pending_hidden.assign(hidden, hidden + n_embd); if (gate35_enabled()) { const float *l7 = llama_get_embeddings_layer_inp(early, 7); if (!l7) return 2; pending_l7.assign(l7, l7 + n_embd); } if (guidance && guidance->record) { if (guidance->last_gate.size()!=GuidedHead::F || guidance->last_guidance.size()!=GuidedHead::H) return 2; guidance->root_h = pending_hidden; guidance->root_token = fallback; guidance->root_gate = guidance->last_gate; guidance->root_guidance = guidance->last_guidance; } pending = true; }
        correction_ms += elapsed(phase);
    }
    const double seconds = elapsed(start) / 1000.; if (opts.tail_budget_prefetch) tail.print_budget_read_stats();
    std::fprintf(stderr, "\nlayerskip generation %d tokens in %.3f seconds, speed: %.3f t/s\n", generated_count, seconds, generated_count / seconds);
    std::fprintf(stderr, "n_drafted = %d\nn_accept = %d\nn_verify = %d\nn_bonus = %d\n", drafted, accepted_total, verifies, bonus_count);
    std::fprintf(stderr, "accept = %.3f%%\nwindow accept = %.3f%%\n", drafted ? 100.0 * accepted_total / drafted : 0., window_total ? 100.0 * accepted_total / window_total : 0.);
    std::fprintf(stderr, "sum-round-actual-max-depth = %d\n", window_total);
    std::fprintf(stderr, "tree nodes = %d\ntree leaves per verify = %.3f\ntree gain stops = %d\ntree calibration observations = %d\n", drafted, verifies ? double(leaves_total) / verifies : 0., gain_stops, feedback);
    std::fprintf(stderr, "batch-gain summary cpu-actions=%d htp-actions=%d cpu-nodes=%d htp-nodes=%d state-sync-ms=%.3f batchhist=%s\n", cpu_count, htp_count, cpu_nodes, htp_nodes, state_sync_ms, batch_hist.c_str());
    if (rescue_enabled) std::fprintf(stderr, "batch-rescue summary actions=%d nodes=%d actual-cpu-ms=%.3f\n", rescue_actions, rescue_nodes, rescue_actual_ms);
    if (guidance) std::fprintf(stderr, "guidance timing updates=%zu update-ms=%.3f delta-calls=%zu delta-ms=%.3f exit-calls=%zu exit-ms=%.3f\n", guidance->head.rounds(), guidance->head.update_us()/1000., guidance->delta_calls, guidance->delta_us/1000., guidance->exit_calls, guidance->exit_us/1000.);
    print_token_trace(generated);
    std::fprintf(stderr, "phase prompt early = %.3f ms\nphase prompt tail = %.3f ms\nphase draft build = %.3f ms\nphase tail verify = %.3f ms\nphase correction early = %.3f ms\nphase match = %.3f ms\nphase KV rollback = %.3f ms\n", prompt_early_ms, prompt_tail_ms, draft_ms, verify_ms, correction_ms, match_ms, rollback_ms);
    std::fprintf(stderr, "tail HTP preload calls = %llu\ntail HTP preload failures = %llu\ntail HTP preload bytes = %llu\ntail HTP preload time = %.3f ms\n", (unsigned long long) tail.htp_preload_calls, (unsigned long long) tail.htp_preload_failures, (unsigned long long) tail.htp_preload_bytes, tail.htp_preload_time_us / 1000.0);
    if (!trajectory.finish()) { std::fprintf(stderr, "trajectory flush failed\n"); return 2; }

    if (fixed_tree) {
        if (fixed_replay) {
            char z,extra;
            if (std::fscanf(fixed_tree," %c",&z)!=1 || z!='Z' ||
                std::fscanf(fixed_tree," %c",&extra)!=EOF) return 2;
        } else if (std::fprintf(fixed_tree,"Z\n")<0 || std::fflush(fixed_tree)) return 2;
        std::fprintf(stderr,"ZXFIX complete\n");
    }
    if(diag_file){if(diag_replay){char t,extra;if(std::fscanf(diag_file," %c",&t)!=1||t!='Z'||std::fscanf(diag_file," %c",&extra)==1){std::fprintf(stderr,"G35TRACE incomplete or trailing trace\n");return 2;}}else if(std::fprintf(diag_file,"Z\n")<0||std::fflush(diag_file)!=0){std::fprintf(stderr,"G35TRACE write failed\n");return 2;}std::fprintf(stderr,"G35TRACE complete\n");}
    return 0;
}


