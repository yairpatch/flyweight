// Conversation memory that grows (one slot, one geometry, an expert cache).
//
// The slot arena keeps the addresses of the whole context, but only the pages
// below the committed length are backed. The pages of the rest sit in front of
// the expert cache as extra slots, so the VRAM in use never changes: a page is
// either conversation or expert cache. Kernels, graphs and offsets see the
// same addresses as with a fixed arena.
//
//   cache range:  [front pages: 0 .. P)[the slots of a full context][draft's experts]
//                  ^ handed over lowest first as the conversation grows
//
// The back of the cache is what prompt chunks and the image model borrow, so
// growth takes the front and nothing about lending changes.

static std::uint64_t qwen_elastic_step() {
    static const std::uint64_t step = [] {
        const char* value = std::getenv("FLYWEIGHT_ELASTIC_KV_STEP");
        const long long parsed = value ? std::strtoll(value, nullptr, 10) : 0;
        return parsed > 0 ? static_cast<std::uint64_t>(parsed) : std::uint64_t{4096};
    }();
    return step;
}

// Rows a pass may touch past the position its caller names.
constexpr std::uint64_t kElasticGuardRows = 64;

// The position-indexed slabs of the arena, from the same fields the layout was
// built from. Everything not listed here stays backed.
static std::vector<QwenElasticSlab> qwen_elastic_slabs(const FlyweightV2QwenRuntime& runtime) {
    std::vector<QwenElasticSlab> slabs;
    const int ck = runtime.options.cache_type_k, cv = runtime.options.cache_type_v;
    const auto attention = [&](const QwenLayerPlan& layer, std::uint64_t heads, std::uint64_t head_dim) {
        for (int cache = 0; cache < 2; ++cache) {
            const auto row = kv_type_bytes(head_dim, cache ? cv : ck);
            for (std::uint64_t head = 0; head < heads; ++head)
                slabs.push_back({(cache ? layer.state_second : layer.state_first) +
                                     head * layer.cache_capacity * row,
                                 layer.cache_capacity, row, 1});
        }
    };
    for (const auto& layer : runtime.layers) {
        if (!layer.attention) continue;
        attention(layer, layer.kv_heads, layer.head_dim);
        if (layer.qsa_ratio && layer.indexer_q != std::numeric_limits<std::uint64_t>::max())
            slabs.push_back({layer.qsa_blocks, layer.cache_capacity / layer.qsa_ratio + 1,
                             runtime.model->config.indexer_key_length * sizeof(float),
                             layer.qsa_ratio});
    }
    if (qwen_spec_drafts(runtime) && runtime.options.mtp_drafts) {
        const auto& layer = runtime.mtp_layer_plan;
        const auto heads = runtime.model->config.attention_kv_heads;
        attention(layer, heads,
                  runtime.model->tensors[layer.static_tensors[2]].shape[1] / heads);
    }
    return slabs;
}

// Which arena pages a conversation of `tokens` rows needs backed.
static std::vector<char> qwen_elastic_needed(const QwenElasticKv& kv, std::uint64_t tokens) {
    std::vector<char> needed(kv.state_handles.size(), 1);
    for (const auto& slab : kv.slabs) {
        const auto rows = std::min(slab.rows, tokens / slab.tokens_per_row + 1);
        const auto begin = slab.offset + rows * slab.row_bytes;
        const auto end = slab.offset + slab.rows * slab.row_bytes;
        for (auto page = (begin + kv.page - 1) / kv.page; (page + 1) * kv.page <= end; ++page)
            needed[page] = 0;
    }
    return needed;
}

// The first slot that lies wholly in backed memory once `taken` front pages
// have gone to the conversation.
static std::size_t qwen_elastic_first_slot(
        const FlyweightV2QwenRuntime& runtime, std::uint64_t taken) {
    const auto& kv = runtime.elastic;
    const auto backed = kv.cache_range + taken * kv.page;
    if (backed <= runtime.expert_cache) return 0;
    return static_cast<std::size_t>(
        (backed - runtime.expert_cache + runtime.expert_slot_bytes - 1) / runtime.expert_slot_bytes);
}

// Recut the cache into even slices over [first, size). Residents whose slot
// now belongs to another layer move on the device; only what no longer fits
// leaves, coldest first. Slices all shift one way, so walking the layers from
// that end always finds the room already vacated.
static void qwen_elastic_recut(FlyweightV2QwenRuntime& runtime, std::size_t first) {
    auto& slots = runtime.expert_slots;
    const auto before = runtime.elastic.first_slot;
    if (first == before) return;
    const auto slices = qwen_cache_slice_count(runtime);
    const auto cut = [&](std::size_t from, std::size_t slice) {
        return from + (slots.size() - from) * slice / slices;
    };
    const auto experts = runtime.model->config.expert_count;
    std::vector<std::size_t> residents;
    for (std::size_t step = 0; step < slices; ++step) {
        const auto slice = first > before ? slices - 1 - step : step;
        const auto begin = cut(first, slice), end = cut(first, slice + 1);
        residents.clear();
        for (auto slot = cut(before, slice); slot < cut(before, slice + 1); ++slot)
            if (slots[slot].valid) residents.push_back(slot);
        if (residents.size() > end - begin) {
            const auto uses = [&](std::size_t slot) {
                const auto key = slots[slot].key;
                return runtime.expert_history[(key >> 32) * experts +
                                              static_cast<std::uint32_t>(key)].frequency;
            };
            std::sort(residents.begin(), residents.end(), [&](std::size_t left, std::size_t right) {
                const auto left_uses = uses(left), right_uses = uses(right);
                if (left_uses != right_uses) return left_uses > right_uses;
                return slots[left].last_used > slots[right].last_used;
            });
            for (auto rank = end - begin; rank < residents.size(); ++rank) {
                runtime.expert_residency.erase(slots[residents[rank]].key);
                slots[residents[rank]] = QwenExpertSlot{};
            }
            residents.resize(end - begin);
        }
        auto target = begin;
        for (const auto slot : residents) {
            if (slot >= begin && slot < end) continue;
            while (target < end && slots[target].valid) ++target;
            if (target == end) throw std::logic_error("native Qwen elastic recut found no room");
            if (flyweight_gpu_copy_device(
                    runtime.expert_cache + target * runtime.expert_slot_bytes,
                    runtime.expert_cache + slot * runtime.expert_slot_bytes,
                    runtime.expert_slot_bytes, runtime.stream) != 0)
                throw std::runtime_error("native Qwen elastic expert move failed");
            slots[target] = slots[slot];
            slots[slot] = QwenExpertSlot{};
            runtime.expert_residency[slots[target].key] = target;
            ++runtime.elastic.moved_experts;
        }
    }
    runtime.elastic.first_slot = first;
}

// FLYWEIGHT_ELASTIC_KV_CHECK=1, for tests: every resident expert must still
// hold its checkpoint bytes after a move.
static void qwen_elastic_check(FlyweightV2QwenRuntime& runtime) {
    static const bool enabled = [] {
        const char* value = std::getenv("FLYWEIGHT_ELASTIC_KV_CHECK");
        return value && value[0] == '1';
    }();
    if (!enabled) return;
    std::vector<std::uint8_t> held(runtime.expert_slot_bytes);
    for (std::size_t index = 0; index < runtime.expert_slots.size(); ++index) {
        const auto& slot = runtime.expert_slots[index];
        if (!slot.valid) continue;
        const auto resident = runtime.expert_residency.find(slot.key);
        bool intact = index >= runtime.elastic.first_slot &&
            resident != runtime.expert_residency.end() && resident->second == index &&
            flyweight_gpu_download(held.data(),
                runtime.expert_cache + index * runtime.expert_slot_bytes,
                held.size(), runtime.stream) == 0 &&
            flyweight_gpu_stream_sync(runtime.stream) == 0;
        std::uint64_t offset = 0;
        for (const auto role : runtime.layers[slot.key >> 32].expert_tensors) {
            const auto& tensor = runtime.model->tensors[role];
            const auto bytes = tensor.size / runtime.model->config.expert_count;
            intact = intact && std::memcmp(held.data() + offset,
                tensor_data(*runtime.model, tensor) +
                    static_cast<std::uint32_t>(slot.key) * bytes, bytes) == 0;
            offset += bytes;
        }
        if (!intact) throw std::logic_error("native Qwen elastic move damaged an expert");
    }
}

// Zero the backed part of the arena (all of a fixed one).
static bool qwen_clear_state(FlyweightV2QwenRuntime& runtime) {
    const auto& kv = runtime.elastic;
    if (!kv.enabled)
        return flyweight_gpu_memset(runtime.state, 0, runtime.state_bytes, runtime.stream) == 0;
    for (std::size_t page = 0; page < kv.state_handles.size();) {
        if (!kv.state_handles[page]) { ++page; continue; }
        auto end = page;
        while (end < kv.state_handles.size() && kv.state_handles[end]) ++end;
        if (flyweight_gpu_memset(runtime.state + page * kv.page, 0,
                                 (end - page) * kv.page, runtime.stream) != 0)
            return false;
        page = end;
    }
    return true;
}

// Back the arena for `tokens` rows exactly: more pages from the cache's front,
// or the spare ones back to it.
static void qwen_elastic_commit(FlyweightV2QwenRuntime& runtime, std::uint64_t tokens) {
    auto& kv = runtime.elastic;
    if (runtime.prefill_lend_active)
        throw std::logic_error("native Qwen conversation memory cannot move under a prompt chunk");
    const auto started = std::chrono::steady_clock::now();
    const auto needed = qwen_elastic_needed(kv, tokens);
    const auto taken = static_cast<std::uint64_t>(std::count(needed.begin(), needed.end(), 1));
    // Nothing on the device may still be reading or filling what moves.
    const auto settle = [&] {
        for (const auto stream : {runtime.stream, runtime.graph_stream,
                                  runtime.prefetch_stream, runtime.predict_stream})
            if (stream && flyweight_gpu_stream_sync(stream) != 0)
                throw std::runtime_error("native Qwen elastic fence failed");
    };
    settle();
    const auto front = [&](std::uint64_t page) { return kv.cache_range + page * kv.page; };
    const auto arena = [&](std::uint64_t page) { return runtime.state + page * kv.page; };
    const auto move = [&](std::uint64_t& from, std::uint64_t from_address,
                          std::uint64_t& to, std::uint64_t to_address) {
        if (flyweight_gpu_page_unmap(from_address, kv.page) != 0 ||
            flyweight_gpu_page_map(to_address, kv.page, from) != 0) {
            // Neither range can be trusted now: refuse every later request.
            runtime.decode_ready = false;
            throw std::runtime_error("native Qwen conversation memory could not be moved");
        }
        to = from;
        from = 0;
    };
    const auto first = qwen_elastic_first_slot(runtime, taken);
    if (taken > kv.taken_pages) {
        qwen_elastic_recut(runtime, first);
        settle();
    }
    auto next = kv.taken_pages;
    for (std::uint64_t page = 0; page < needed.size(); ++page) {
        if (needed[page] && !kv.state_handles[page]) {
            move(kv.front_handles[next], front(next), kv.state_handles[page], arena(page));
            ++next;
            if (flyweight_gpu_memset(arena(page), 0, kv.page, runtime.stream) != 0)
                throw std::runtime_error("native Qwen elastic clear failed");
        } else if (!needed[page] && kv.state_handles[page]) {
            --next;
            move(kv.state_handles[page], arena(page), kv.front_handles[next], front(next));
        }
    }
    const bool shrunk = taken < kv.taken_pages;
    kv.taken_pages = next;
    kv.tokens = tokens;
    if (shrunk) qwen_elastic_recut(runtime, first);
    settle();
    qwen_elastic_check(runtime);
    qwen_route_prior_refresh(runtime);
    static const bool trace = [] {
        const char* value = std::getenv("FLYWEIGHT_ELASTIC_KV_TRACE");
        return value && value[0] == '1';
    }();
    if (trace)
        std::fprintf(stderr, "[elastic] %llu tokens backed, %zu expert slots, %llu moved so far, %.1f ms\n",
            static_cast<unsigned long long>(tokens), runtime.expert_slots.size() - kv.first_slot,
            static_cast<unsigned long long>(kv.moved_experts),
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count());
}

static std::uint64_t qwen_elastic_round(
        const FlyweightV2QwenRuntime& runtime, std::uint64_t tokens) {
    const auto step = qwen_elastic_step();
    return std::min<std::uint64_t>((tokens + kElasticGuardRows + step - 1) / step * step,
                                   runtime.options.context_limit);
}

// Every pass that writes rows calls this with the position it will reach.
static void qwen_elastic_reserve(FlyweightV2QwenRuntime& runtime, std::uint64_t tokens) {
    const auto& kv = runtime.elastic;
    if (!kv.enabled || kv.tokens >= runtime.options.context_limit ||
        tokens + kElasticGuardRows <= kv.tokens) return;
    qwen_elastic_commit(runtime, qwen_elastic_round(runtime, tokens));
}

// A prompt's start: what a longer earlier conversation held goes back to the
// experts. The prompt's own room is taken chunk by chunk, before each chunk
// borrows the cache, so its early chunks still find most of the slots.
static void qwen_elastic_trim(FlyweightV2QwenRuntime& runtime, std::uint64_t tokens) {
    const auto& kv = runtime.elastic;
    if (!kv.enabled) return;
    const auto target = qwen_elastic_round(
        runtime, std::max(tokens + qwen_elastic_step() / 4, runtime.mtp_cache_tokens));
    if (target + qwen_elastic_step() < kv.tokens) qwen_elastic_commit(runtime, target);
}

// Whether a wide prompt chunk starting at `position` can borrow its slots: the
// 85% ceiling prepare applies, on the slots left once the chunk has its room.
static bool qwen_wide_chunk_fits(
        const FlyweightV2QwenRuntime& runtime, std::uint64_t position) {
    if (!runtime.wide_chunk_slots) return false;
    const auto& kv = runtime.elastic;
    if (!kv.enabled) return true;
    const auto tokens = std::max(kv.tokens, qwen_elastic_round(
        runtime, std::max(position, runtime.mtp_cache_tokens) + runtime.wide_chunk_rows));
    const auto needed = qwen_elastic_needed(kv, tokens);
    const auto taken = static_cast<std::uint64_t>(std::count(needed.begin(), needed.end(), 1));
    const auto live = runtime.expert_slots.size() - qwen_elastic_first_slot(runtime, taken);
    const auto lent = runtime.wide_chunk_slots -
        std::min<std::size_t>(runtime.wide_chunk_slots, runtime.mtp_tail_slots());
    return lent * 100 <= live * 85;
}

static void qwen_elastic_close(FlyweightV2QwenRuntime& runtime) {
    auto& kv = runtime.elastic;
    if (kv.page) {
        for (const auto stream : {runtime.stream, runtime.graph_stream,
                                  runtime.prefetch_stream, runtime.predict_stream})
            if (stream) flyweight_gpu_stream_sync(stream);
        const auto drop = [&](std::vector<std::uint64_t>& handles, std::uint64_t base) {
            for (std::size_t page = 0; page < handles.size(); ++page)
                if (handles[page]) {
                    flyweight_gpu_page_unmap(base + page * kv.page, kv.page);
                    flyweight_gpu_page_destroy(handles[page]);
                }
        };
        drop(kv.state_handles, kv.state_range);
        drop(kv.front_handles, kv.cache_range);
        if (kv.fixed_handle) {
            if (kv.fixed_mapped)
                flyweight_gpu_page_unmap(
                    kv.cache_range + kv.front_handles.size() * kv.page, kv.fixed_bytes);
            flyweight_gpu_page_destroy(kv.fixed_handle);
        }
        if (kv.state_range) flyweight_gpu_range_release(kv.state_range, kv.state_handles.size() * kv.page);
        if (kv.cache_range)
            flyweight_gpu_range_release(
                kv.cache_range, kv.front_handles.size() * kv.page + kv.fixed_bytes);
        if (kv.enabled) {
            runtime.expert_cache = 0;
            if (!runtime.sequences.empty()) runtime.sequences[0].state = 0;
        }
    }
    kv = QwenElasticKv{};
}

// Allocate the slot arena and the expert cache this way, or leave both to the
// plain allocations (false). Runs once the layout and the cache's size for a
// full context are known.
static bool qwen_elastic_open(FlyweightV2QwenRuntime& runtime) {
    const char* setting = std::getenv("FLYWEIGHT_ELASTIC_KV");
    if ((setting && setting[0] == '0') || !runtime.qwen4exp ||
        runtime.sequences.size() != 1 || runtime.geometries.size() != 1 ||
        !runtime.expert_cache_bytes || !runtime.expert_slot_bytes ||
        !runtime.whole_expert_layer_slots.empty() || runtime.options.strict_resident ||
        runtime.expert_mode != flyweight::v2::ExpertExecutionMode::hybrid)
        return false;
    auto& kv = runtime.elastic;
    kv = QwenElasticKv{};
    const auto page = flyweight_gpu_page_bytes();
    if (!page) return false;
    kv.page = page;
    kv.slabs = qwen_elastic_slabs(runtime);
    const auto pages = (runtime.state_bytes + page - 1) / page;
    kv.state_handles.assign(pages, 0);
    kv.front_handles.assign(pages, 0);
    const auto initial = qwen_elastic_round(runtime, 0);
    const auto needed = qwen_elastic_needed(kv, initial);
    const auto taken = static_cast<std::uint64_t>(std::count(needed.begin(), needed.end(), 1));
    const auto slot_bytes = runtime.expert_slot_bytes;
    const auto base_slots = runtime.expert_cache_bytes / slot_bytes;
    const auto front_slots = std::min<std::uint64_t>(
        pages * page / slot_bytes, qwen_cache_expert_total(runtime) - base_slots);
    // Too little to gain: a short context, or every expert already resident.
    const auto least = qwen_cache_slice_count(runtime);
    if ((pages - taken) * page < least * slot_bytes || front_slots < least) {
        kv = QwenElasticKv{};
        return false;
    }
    kv.fixed_bytes = (device_align(runtime.expert_cache_bytes) + runtime.mtp_tail_bytes +
                      page - 1) / page * page;
    bool ok = flyweight_gpu_range_reserve(pages * page, &kv.state_range) == 0 &&
        flyweight_gpu_range_reserve(pages * page + kv.fixed_bytes, &kv.cache_range) == 0 &&
        flyweight_gpu_page_create(kv.fixed_bytes, &kv.fixed_handle) == 0 &&
        flyweight_gpu_page_map(kv.cache_range + pages * page, kv.fixed_bytes, kv.fixed_handle) == 0;
    kv.fixed_mapped = ok;
    std::uint64_t next = taken;
    for (std::uint64_t index = 0; ok && index < pages; ++index) {
        std::uint64_t handle = 0;
        ok = flyweight_gpu_page_create(page, &handle) == 0;
        if (!ok) break;
        const auto address = needed[index] ? kv.state_range + index * page
                                           : kv.cache_range + next * page;
        ok = flyweight_gpu_page_map(address, page, handle) == 0;
        if (!ok) { flyweight_gpu_page_destroy(handle); break; }
        if (needed[index]) kv.state_handles[index] = handle;
        else kv.front_handles[next++] = handle;
    }
    if (!ok) {
        qwen_elastic_close(runtime);
        return false;
    }
    kv.enabled = true;
    kv.taken_pages = taken;
    kv.tokens = initial;
    kv.front_slots = static_cast<std::size_t>(front_slots);
    runtime.sequences[0].state = kv.state_range;
    runtime.expert_cache = kv.cache_range + pages * page - front_slots * slot_bytes;
    kv.first_slot = qwen_elastic_first_slot(runtime, taken);
    return true;
}
