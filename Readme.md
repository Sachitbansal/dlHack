# A 24GB-feasible VLN stack: StreamVLN/NaVILA core with topo-metric memory and Redis+Qdrant caching

**The single best answer** for your competition is a hybrid system built on **Qwen2.5-VL-7B (QLoRA-tuned)** or **StreamVLN / NaVILA** (both RGB-only, 24GB-fittable) as the vision-language core, an **ETPNav/BEVBert-style topo-metric map** for spatial memory, **Qdrant (embedded) + Redis 8 with RediSearch HNSW** for landmark retrieval and caching, and **LLaMA-Factory QLoRA (NF4, r=16)** for fine-tuning on RxR. **KITTI-360 is not a VLN dataset** — it has no navigation instructions — so either swap it for Touchdown/map2seq or plan to synthesize instructions over it, which itself becomes a defensible novel contribution. The five most competitive novelty angles given your constraints are: **(1) unified indoor+outdoor VLN**, **(2) Mamba/SSM-based episodic memory replacing O(T²) transformer history**, **(3) cross-lingual RxR using SigLIP 2 and language-adversarial training**, **(4) a real-time Redis+Qdrant semantic map as a systems contribution**, and **(5) uncertainty-gated self-correction with VLM confidence scoring**. Below is the full technical breakdown with model IDs, repos, benchmarks, memory budgets, and architecture.

## The competitive VLN model landscape in April 2026

The VLN field has clearly bifurcated into two camps: **compact specialist transformers** (HAMT, DUET, BEVBert, ETPNav) at 100–300M params, and **large VLA-style video-language models** (NaVid, Uni-NaVid, NaVILA, StreamVLN) at 7–8B params that fit on a single 24GB GPU only with careful engineering. The table below summarizes what matters for your RTX A5000 setup, with benchmark numbers from RxR-CE val-unseen (the realistic continuous-environment variant):

| Model | Venue | Params | R2R-CE SR/SPL | RxR-CE SR/SPL/nDTW | VRAM | Key property |
|---|---|---|---|---|---|---|
| **StreamVLN** | ICRA '26 (arXiv 2507.05240) | LLaVA-Video-7B | **56.9/51.9** | **52.9/46.0/63.7** | ~20–22 GB | Current SOTA RGB-only; slow/fast KV cache |
| **NaVILA** | RSS '25 (arXiv 2412.04453) | SigLIP + LLaMA-3-8B | 54/49 | 49/37/57 | ≥24 GB | Hierarchical: VLM → mid-level language → RL locomotion |
| **Uni-NaVid** | RSS '25 (arXiv 2412.06224) | LLaMA-VID 7B | 47/36 | 41/28/53 | ~18 GB | Token merging, multi-task (VLN+ObjNav+EQA) |
| **NaVid** | RSS '24 (arXiv 2402.15852) | LLaMA-VID 7B | 37.4/35.9 | 23.8/21.2/41.8 | ~16–18 GB | Monocular RGB, pioneering VLM-VLN |
| **ETPNav** | TPAMI '24 (arXiv 2304.03047) | CLIP-ViT + BERT | 57/49 | 54.7/44.8/61.9 | ~10–12 GB | Topo-metric SOTA among small models |
| **BEVBert** | ICCV '23 (arXiv 2212.04385) | ViT + BEV + XLM | 59/50 | 68.5/—/69.6 | ~10–12 GB | Best RxR nDTW among small models |
| **DUET** | CVPR '22 (arXiv 2202.11742) | ViT + LXMERT | 72/60 (discrete) | — | ~8 GB | Dual-scale graph transformer |
| **HAMT** | NeurIPS '21 (arXiv 2110.13309) | Hier-ViT + BERT | 66/61 (discrete) | 56.5/—/63.1 | ~6–8 GB | History-aware transformer |

Repositories in daily maintenance as of April 2026 are **InternRobotics/StreamVLN**, **AnjieCheng/NaVILA**, **PKU-EPIC/Uni-NaVid**, and the MarSaKi forks of **BEVBert/ETPNav**. **NavGPT, MapGPT, and InstructNav all rely on GPT-4/4V API calls**, which your rules exclude. **VLFM is an ObjectNav system, not an instruction-following VLN model** — useful as a value-map module but not a competitor.

**For your setup, the pragmatic ranking is StreamVLN ≥ NaVILA > Uni-NaVid > ETPNav/BEVBert**. StreamVLN is the strongest RGB-only open model and was specifically validated on a 24GB 4090; it runs ~0.27s per 4-action chunk. Its only catch is a **CC-BY-NC-SA-4.0 license** (fine for a competition, blocks commercial product). NaVILA's **two-timescale architecture (VLM @ 1 Hz emits language actions, low-level controller @ 50 Hz executes)** is the cleanest fit for Gazebo because it decouples planning from actuation — exactly your stated role boundary.

## Choosing the vision-language backbone

If you build from a general VLM rather than a pre-made VLN model, **Qwen2.5-VL-7B-Instruct** (`Qwen/Qwen2.5-VL-7B-Instruct`, Apache-2.0) is the decisive winner. Its three properties matter more for VLN than raw MMBench score: **native bbox and point output with absolute coordinates** (solves waypoint selection without a grounding head), **M-RoPE (multimodal rotary position embedding)** that decomposes into 1D-text / 2D-image / 3D-video axes (designed for temporal navigation reasoning), and **dynamic FPS sampling with 32K+ context** for long-horizon episode history. It scores 83.5 on MMBench-EN, 58.6 on MMMU-val, and leads 7B-class models on grounding benchmarks.

The practical VRAM calculus on 24 GB is stark. A 7B model at FP16 consumes ~14–16 GB of weights alone, leaving only ~8–10 GB for vision features, depth encoder, KV cache, and LoRA optimizer states — and multi-view panorama inputs routinely OOM at default `max_pixels`. **The decisive move is 4-bit quantization via unsloth** (`unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit`, ~6 GB weights), freeing 18 GB for activations and training state. If you need 6+ simultaneous viewpoints, drop to **Qwen2.5-VL-3B-Instruct** at FP16 (~8 GB) to preserve M-RoPE and pointing while gaining headroom.

Three backup options solve specific failure modes:

- **InternVL2.5-4B** (`OpenGVLab/InternVL2_5-4B`, MIT code) — best 4B-tier open model (MMBench 81.1, MMMU 52.3), SOTA multi-image understanding at small scale via dynamic 448×448 tiling with pixel-shuffle. Choose this over Qwen2.5-VL-3B if multi-image (vs video) panorama processing matters more than pointing.
- **MiniCPM-V 2.6** (8B, SigLIP+Qwen2-7B, `openbmb/MiniCPM-V-2_6`) — uses only **640 visual tokens for 1.8 MP images (75% fewer than competitors)**, leaving abundant KV headroom, and beats LLaVA-NeXT-Video-34B on Video-MME. Best for dense multi-view when pointing is not required.
- **Molmo-7B-D** (`allenai/Molmo-7B-D-0924`, fully Apache-2.0 including PixMo data) — dedicated 2D pointing backbone, authors explicitly frame pointing for robot waypoint selection. Choose if you want to out-innovate on affordance grounding.

**Eliminate these for VLN:** LLaVA-1.5/1.6, InstructBLIP, PaliGemma 2 (all single-image, weak 3D spatial), CogVLM2 (19B, doesn't fit comfortably), and SpatialRGPT (CC-BY-NC research-only). Borrow SpatialRGPT's **depth-plugin pattern** — a parallel depth-SigLIP branch concatenated at the projector — into your Qwen2.5-VL stack without adopting the whole model.

## Memory and mapping — a hybrid topo-metric core with open-vocab scene memory

The SOTA pattern across every competitive VLN-CE model is **hybrid topological-metric**: a topological graph of visited viewpoints for long-horizon planning plus a local metric BEV for short-range action selection. BEVBert and ETPNav both use this; BEVBert's 21×21 local BEV plus global topo graph won on RxR-CE. **Adopt this as your map architecture** regardless of which VLM you use on top.

For **persistent semantic memory that survives across episodes** and enables open-vocabulary landmark queries, the cleanest choice is a **HOV-SG-style hierarchical scene graph** (arXiv 2403.17846, hovsg.github.io). HOV-SG organizes the scene as floor → room → object nodes with CLIP ViT-H/14 features, achieves 84.88% AUC on HM3DSem, and uses **~75% less memory than VLMaps** while matching ConceptGraphs on retrieval quality. Its Voronoi connectivity graph is explicitly designed for multi-floor VLN planning. VLMaps (arXiv 2210.05714) is the simpler baseline if you want pixel-grid semantics; ConceptGraphs (arXiv 2309.16650) is the alternative if you want LLM-friendly object-centric memory.

Avoid language-NeRF approaches (LERF, LangSplat) for online navigation: they require per-scene offline training (~50 min on V100) and are static. LangSplat queries at ~122 ms on A100 are fast enough for inference, but construction latency rules them out for novel scenes. Use them only if you have prebuilt scene priors.

For **episodic trajectory memory** — the core weakness of long-horizon RxR — two viable paths exist. The safe path is the **ETPNav/DUET graph update** approach where each waypoint becomes a node, yielding bounded O(V²) attention. The innovative path is **Mamba/SSM-based compression**: **COSMO** (arXiv 2503.24065) demonstrates a cross-modal SSM dual-stream for VLN achieving comparable SR to DUET with **only 9.3% of the FLOPs and 28M params (15% of DUET)**. VL-Mamba (arXiv 2403.13600) shows Mamba works as a general VLM backbone. Replacing the transformer history in NaVid with a Mamba-2.8B decoder via VL-Mamba's VSS connector is a concrete novelty-with-precedent contribution.

## Vector database and Redis caching design

At your scale (10K–100K CLIP/SigLIP vectors per episode or scene), **the right vector store is Qdrant embedded** — a single 50 MB Rust binary with best-in-class filterable HNSW that preserves accuracy during pre-filtering (FAISS's post-filtering can collapse recall). Expect **2–5 ms per query** at 100K vectors with payload filters like `{floor, room, timestamp}`. FAISS HNSW remains the library choice if you don't need CRUD or persistence; Milvus is overkill below 10M vectors; Chroma is fine for development but not production latency; pgvectorscale only dominates beyond 10M vectors where its 471 QPS crushes Qdrant's 41 QPS, which is irrelevant at VLN scales.

**Redis 8 with RediSearch HNSW** is the right caching layer — not a replacement for Qdrant but a complement. The schema `FT.CREATE idx SCHEMA emb VECTOR HNSW 10 TYPE FLOAT32 DIM 512 DISTANCE_METRIC COSINE M 16 EF_CONSTRUCTION 200` gives sub-millisecond writes and ~5 ms KNN at 10K–100K vectors. The high-leverage Redis patterns for VLN are four specific caches:

1. **Image-hash → embedding cache** via `HSET emb:sha256:<hash> vec <bytes>` — skips re-encoding revisited panoramas and typically saves 5–20 ms/step, which is huge within a 1 s budget.
2. **Landmark cache with spatial filter** using `GEOADD landmarks x y scene_id` combined with `FT.CREATE` over landmark CLIP embeddings, enabling hybrid geo-radius + vector KNN in one call.
3. **Action history LRU** via `LPUSH act:<episode> <action>; LTRIM 0 255` with per-episode `EXPIRE`.
4. **Map tile cache** keyed `tile:{scene}:{z}:{x}:{y}` using RedisJSON with TTL.

A Bloom filter (`BF.ADD`) in front of #1 skips encoding for already-seen frames with zero false negatives. **The architectural rule is: Redis for sub-ms CRUD and dedup, Qdrant for filterable vector retrieval, FAISS only inside the model for in-GPU nearest-neighbor over short token sequences.**

## Fine-tuning recipe for 24GB

**LLaMA-Factory is the primary framework** (`hiyouga/LLaMA-Factory`, ACL 2024) — it handles LLaVA-Video, Qwen2-VL, Qwen2.5-VL, InternVL3, LLaMA-VID, and Phi-3.5-V via configs, integrates DoRA/LongLoRA/PiSSA/FlashAttn-2/Unsloth/Liger/DeepSpeed, and supports 2–8 bit quantization (bnb/HQQ/AWQ/GPTQ/EETQ/AQLM). Use **ms-swift** as backup if you need Megatron for larger models; use **raw HF PEFT + TRL + bitsandbytes** only if you are adding a custom VLA action head that LLaMA-Factory cannot express.

The canonical 24GB QLoRA recipe for a 7B VLM is **NF4 base + rank-16 LoRA (α=32) + paged_adamw_8bit + bf16 + gradient checkpointing + FlashAttention-2 + sequence packing**, targeting `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` with **vision tower frozen** and **projector fully tuned** (the NaVid/NaVILA convention). Learning rate 1e-4 to 2e-4 for LoRA, cosine schedule with 3% warmup, effective batch 16 via gradient accumulation of 16 at micro-batch 1. **At 1 FPS video sampling with 64 tokens/frame via token merging** (Uni-NaVid's trick), a 30-step episode fits comfortably. For 13B you need DeepSpeed ZeRO-2 with CPU offload — tight but feasible on 24 GB.

**For VLN-specific training, the order is DAgger → teacher forcing → auxiliary losses.** DAgger with an LMDB fp16 trajectory cache (the VLN-CE standard `dagger_trainer` with `IL.DAGGER.lmdb_fp16`) is the dominant paradigm; StreamVLN uses 240K DAgger + 450K expert clips across R2R, EnvDrop, RxR, and ScaleVLN. Layer in four auxiliary losses from Zhu 2020 (progress monitor, next-action prediction, instruction-trajectory matching, masked-path modeling) which collectively add 3–5% SR. **The SAME data mixing ratio is `ScaleVLN:R2R:RxR-EN:CVDN:REVERIE:SOON:Habitat-Web = 10:1:1:1:1:1:2`** — this is the currently recommended recipe.

## The KITTI-360 problem and how to turn it into a contribution

**KITTI-360 is not a VLN dataset and has no natural-language instructions** — it is a 73.7 km urban-driving perception benchmark with semantic/instance labels, stereo RGB, fisheye, Velodyne LiDAR, and GPS/IMU (Liao, Xie, Geiger, TPAMI 2022). No VLN model in the literature has been validated on it. You have three realistic paths:

The **safe path** is to swap in a real outdoor VLN dataset: **Touchdown** (9,326 Manhattan Street-View instructions), **map2seq** (StreetLearn-based landmark navigation), or **Talk2Nav** (10,714 long-range routes). All have established leaderboards and indoor-outdoor transfer papers.

The **ambitious path** — and the one that gives you a defensible novel contribution — is to **synthesize VLN instructions over KITTI-360 trajectories using Marky-mT5 or a captioning VLM**, creating the first indoor+outdoor unified VLN benchmark. This is genuinely novel: Uni-NaVid unifies four indoor tasks but **excludes outdoor**, and no published model has been jointly trained on RxR indoor + urban outdoor. You can frame the competition submission as **"Unified RxR+KITTI-360 VLN via synthesized outdoor instructions"**, reporting transfer both directions.

The **hybrid path** uses KITTI-360 as a perception pre-training corpus (semantic priors, depth supervision for Depth-Anything-V2 fine-tuning, open-vocab landmark distillation) while running actual instruction-following evaluation on RxR-Habitat plus a synthesized evaluation set.

## Five defensible novel contributions

Given your constraints (24GB, on-device models, novelty required), these are the novelty angles with the best effort-to-impact ratio, each grounded in a paper showing the specific limitation:

1. **Unified indoor+outdoor VLN via task-tag tokens and MoE gating** — Uni-NaVid (arXiv 2412.06224) unifies four *indoor* tasks; no published model covers both. Train NaVid-style VLA with QLoRA on RxR-CE + Touchdown + map2seq + KITTI-360-synth, using `[INDOOR]`/`[OUTDOOR]` task tokens and SAME-style MoE gating.

2. **Mamba/SSM episodic memory replacing transformer history** — COSMO (arXiv 2503.24065) proves SSMs can match DUET on VLN at 9.3% of the FLOPs. Swap Vicuna-7B in NaVid for Mamba-2.8B via VL-Mamba's VSS connector; LoRA-tune on RxR. Report inference speedup and the ability to retain full 50-step history without token merging.

3. **Cross-lingual RxR with SigLIP 2 and language-adversarial training** — the original RxR paper (Ku EMNLP 2020) explicitly reports that monolingual agents beat multilingual, an unsolved transfer gap. Replace text encoder with SigLIP 2's 109-language backbone (arXiv 2502.14786) and add a gradient-reversal language-adversarial loss. Most subsequent RxR work (MARVAL, ScaleVLN) publishes only English numbers — Hindi and Telugu results are wide open.

4. **Real-time Redis+Qdrant semantic map with sub-second VLN loop** — a systems contribution rather than an algorithm. STE-VLN achieves 0.02 ms retrieval latency offline; Memoir (arXiv 2510.08553) reports 0.31 s retrieval in its imagination pipeline. Publish the first end-to-end ROS2 bridge where Redis is updated at 10 Hz by the perception thread and the VLM planner queries at 2 Hz, with Qdrant payload-filtered ANN as the retrieval backbone.

5. **Uncertainty-gated self-correction and ask-for-help** — modern VLM agents (NaVid, NaVILA) fail silently and do not backtrack, a gap explicitly noted in CycleVLA (2025) and AIUTA (arXiv 2412.01250). Combine action-logit entropy (calibrated via temperature scaling) with an instruction-path alignment score (Khanna et al. arXiv 2411.05831); threshold triggers FAST-style backtracking (arXiv 1903.02547) and MBR decoding over 8 sampled rollouts. Evaluate on vague-instruction RxR subsets.

## The recommended end-to-end stack

The target budget is ~15 GB GPU with ~9 GB headroom, and ~600–800 ms per decision step within your 1 s tolerance. The data flow through one navigation step is:

1. **Perception (~260 ms)** — panorama RGB encoded by Qwen2.5-VL's ViT (or CLIP ViT-B/16 reusable via Redis hash cache), Depth-Anything-V2-Small (25M params, ~60 ms) produces metric depth.
2. **Map update (~50 ms)** — depth unprojected into local BEV (0.05 m cells, 20×20), topo node created if waypoint threshold met, HOV-SG scene graph updated asynchronously.
3. **Retrieval (~10 ms)** — instruction-derived SigLIP embedding queries Qdrant with floor-filtered HNSW for candidate landmarks; Redis checks image-hash cache and Bloom filter.
4. **Planning (~150 ms)** — Qwen2.5-VL-7B (4-bit QLoRA-tuned) consumes current panorama tokens, depth-plugin branch, retrieved landmark tokens, recent action history from Redis LRU, and instruction. Outputs mid-level language action token.
5. **Action (~50 ms)** — hierarchical controller (NaVILA pattern) translates "turn right 30° then forward 2 m" into velocity commands to Gazebo.

The concrete GPU memory allocation is: planner/VLM ~8 GB (4-bit quantized), vision encoders (CLIP + SigLIP 2) ~2.5 GB, Depth-Anything-V2-S ~0.6 GB, BEV features and activations ~2 GB, working KV cache ~1 GB, ~6 GB reserve for batch and fragmentation — total ~20 GB with comfortable slack. Qdrant's index sits in CPU RAM (~200 MB for 100K × 512f32 vectors), and Redis runs as a sidecar container.

The software versions to lock in as of April 2026 are **PyTorch 2.4+ / CUDA 12.1, Habitat-Sim/Lab 0.3.x** for RxR-Habitat evaluation, **transformers 4.44+, timm 1.0+, open_clip_torch 2.26+, FAISS 1.8, Qdrant 1.11+, Redis 8 with RediSearch 2.10+, Depth-Anything-V2**, **LLaMA-Factory** for training, and **mamba-ssm 2.x** if you pursue the SSM-memory novelty. License-wise, Qwen2.5-VL (Apache-2.0), InternVL code (MIT), Depth-Anything-V2 (Apache-2.0), Qdrant (Apache-2.0), and Redis 8 (RSALv2/SSPL — fine for competition) are all clean; StreamVLN weights are CC-BY-NC-SA-4.0 which is acceptable for a competition but flag this in your writeup. All models trained on Matterport3D features inherit MP3D's research-only terms.

## Evaluation plan

For RxR evaluation use the **EvalAI RxR-Habitat server** (eval.ai/web/challenges/challenge-page/1271), which aggregates all three languages and reports nDTW, SR, SPL, and sDTW; run local val-unseen benchmarking via `rxr/metrics.py` and the `VLN-CE@rxr-habitat-challenge` branch. For Gazebo, instrument the three metrics that matter: **Success@{1m, 3m, 5m}** for indoor and **Success@{5m, 10m}** for outdoor, **SPL** computed as `success × shortest_path / max(path_taken, shortest_path)`, and **nDTW** over recorded (x,y) trajectories using `dtw-python`. Add collision count and time-to-goal for engineering visibility. If you pursue the multilingual novelty, report per-language SR and nDTW separately so the cross-lingual gap is visible.

## Conclusion

The tractable winning strategy is **not** to train a new VLN model from scratch but to **stack proven components the right way** — Qwen2.5-VL-7B at 4-bit as planner, ETPNav-style topo-metric map for geometry, HOV-SG for persistent open-vocab memory, Qdrant for filterable retrieval, Redis for sub-millisecond caching, and a NaVILA-style hierarchical controller for Gazebo actuation. The stack fits in 15 GB of your 24 GB budget, runs in ~700 ms per step, and leaves headroom for one defensible novelty: either the unified indoor+outdoor setup (highest impact), the Mamba episodic memory (strongest technical depth), or the cross-lingual RxR push (lowest risk given precedent). The single most important realization is that **KITTI-360 has no instructions** — recognizing and naming this gap is itself a contribution, and synthesizing outdoor VLN data over it is a legitimate paper-worthy angle rather than a problem to hide.
