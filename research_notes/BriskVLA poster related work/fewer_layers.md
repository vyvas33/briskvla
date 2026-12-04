# Fewer layers and a smaller action expert

Verified bibliography for a robotics poster next to BriskVLA. Scope is depth, width, which layers to keep, early exit, and distillation into a smaller action expert. Denoising-step reduction is out of scope. Layer counts below are only those printed in the opened paper (or, where noted, in a later paper that states them). Student-project measurements (16 expert layers, the four 8-of-16 masks, 417 ms / 258 ms) are not treated as published SmolVLA facts.

## What the papers actually answer

SmolVLA’s own paper does not choose which action-expert layers to keep. It drops a prefix of the VLM (first \(N\) layers, with \(N = L/2\) as the operating point), compares that with skipping every second VLM layer, and shrinks the expert’s hidden size to \(0.75 \times d\). It never states an expert depth. A later paper, Shallow-π, is the one that writes “SmolVLA’s action head contains 16 transformer layers.”

No opened paper trains the four BriskVLA masks (early 0–7, late 8–15, spread 0,1,4,5,8,9,12,13, alternating 0,3,4,7,8,11,12,15) on a cross-attending action expert. The closest result is Shallow-π: uniformly subsample both the VLM and the flow action head from 18 layers to 6, initialize from those teacher layers, and distill. On π-like models, test-time deletion of the least sensitive layers collapses after three removals, and early layers are more sensitive than late ones even when cosine similarity says otherwise.

No opened VLA or action-expert paper fuses FFNs across depth. The method with that name is an LLM paper (NeurIPS 2025). VLA papers that say “FFN” and “expert” in 2025–2026 replace one FFN with a mixture of experts. That is the opposite operation.

## Ranked papers

Ranked by how directly they compare to keeping 8 of 16 cross-attending action-expert layers, with or without distillation from the 16-layer teacher.

### 1. Shallow-π: Knowledge Distillation for Flow-based VLAs

- Authors: Boseong Jeon, Yunho Choi, Taehan Kim (Samsung Research; affiliation line in the HTML is garbled, names and samsung.com emails are clear).
- Year: 2026 (v1 dated 28 Jan 2026).
- Venue: arXiv preprint. An IROS poster page exists; acceptance was not verified in the paper.
- arXiv: [2601.20262](https://arxiv.org/abs/2601.20262)
- Claim: Distilling a flow VLA into a student whose VLM and action head are both uniformly subsampled from 18 layers to 6 keeps success within 1 absolute point of the teacher on standard manipulation benchmarks and more than doubles inference speed.
- Stated depth / subset: Teacher depth 18 for both the VLM backbone and the flow action head, compressed to 6 (ablations also at 9 and 4). Initialization is TinyBERT-style uniform subsampling of teacher layers. The paper says sensitivity-based choice of which layers to copy gives no extra benefit once the student is trained long enough. Losses are flow-matching task loss, teacher-velocity \(\ell_2\), and KL on action-to-VLM attention at one layer (middle layer best). Table 1, 6-layer student: 93.0 with task loss only, 93.9 with task plus teacher velocity, 94.6 with both plus middle-layer attention distillation. Attention distillation on all tokens, not just action tokens, drops the 6-layer student to 61.5 and the 9-layer student to 0. Skipping individual layers of π0.5 on LIBERO: layers 1–2 hurt more than layers 16–17, despite higher cosine similarity between 1 and 2. Deleting layers in increasing sensitivity order (13, then 15, then 16, then 11, …) collapses success once more than three layers are removed. The paper also states that SmolVLA’s action head has 16 transformer layers.
- Comparison: This is the direct neighbor. It distills a deep flow action expert into a shallower one, and it checks uniform subsampling against sensitivity-based layer choice. It is not the BriskVLA experiment: both stacks are shortened together because π-style experts mirror VLM depth and attend at every layer; the VLM is not left frozen at 16 layers; the reported subset is uniform rather than early / late / spread / alternating; and the “no distillation” row is still initialized from subsampled teacher weights, not trained from a fresh shallow expert.

### 2. SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics

- Authors: Mustafa Shukor, Dana Aubakirova, Francesco Capuano, Pepijn Kooijmans, Steven Palma, Adil Zouitine, Michel Aractingi, Caroline Pascal, Martino Russi, Andres Marafioti, Simon Alibert, Matthieu Cord, Thomas Wolf, Remi Cadene.
- Year: 2025.
- Venue: arXiv preprint (venue not stated in the fetched paper).
- arXiv: [2506.01844](https://arxiv.org/abs/2506.01844)
- Claim: A frozen SmolVLM-2 backbone plus a flow-matching action expert can drop the upper VLM layers and use a narrower expert, and interleaving cross-attention with causal self-attention beats either attention type alone.
- Stated depth / subset: The expert reads VLM features up to layer \(N\), and the paper sets \(N = L/2\), which it says halves the compute of both the LLM and the action expert. Upper \(L - N\) VLM layers are discarded before training. Table 8 (LIBERO average success, frozen VLM, expert trained from scratch, 500M-class VLM): \(N = 8\) → 75.0, \(N = 16\) → 78.5, \(N = 24\) → 79.5, \(N = 32\) → 80.3, skip every second layer → 75.5, a 256M VLM → 75.8. The paper says the first half of the layers is a good speed/success tradeoff, and that skip-every-second beats the smaller VLM but loses to the prefix \(N < L\). It does not label which table row is \(L/2\). Expert width, not depth, is ablated (Table 9, fraction of VLM width \(d\)): \(1.00\) → 82.3, \(0.75\) → 77.5, \(0.50\) → 80.3, \(0.25\) → 73.8. The text still recommends \(0.75 \times d\). Attention (Table 6): interleaved CA+SA 85.5, cross-attention only 79.0, self-attention only 74.5. The architecture section does not print an expert layer count. The 16-layer action-head figure appears in Shallow-π, not here.
- Comparison: This is the model BriskVLA modifies, and it is not the experiment. The published layer ablation is a VLM prefix versus every-other VLM layer, plus expert width. It does not compare early, late, spread, and alternating subsets of the expert, and it does not distill a 16-layer expert into an 8-layer expert. “Halving the action expert’s cost” at \(N = L/2\) means expert compute tracks how many VLM layers are kept; it is not a study of which expert blocks to retain inside a fixed 16.

### 3. EfficientVLA: Training-Free Acceleration and Compression for Vision-Language-Action Models

- Authors: Yantai Yang, Yuhao Wang, Zichen Wen, Luo Zhongwei, Chang Zou, Zhipeng Zhang, Chuan Wen, Linfeng Zhang.
- Year: 2025.
- Venue: NeurIPS 2025 (proceedings PDF checked). Also [arXiv:2506.10100](https://arxiv.org/abs/2506.10100).
- Claim: On CogACT, ranking language-module layers by how little they change the hidden state and deleting the lowest-ranked layers, together with visual-token pruning and diffusion-feature caching, gives a \(1.93\times\) speedup, cuts FLOPs to 28.9%, and drops SIMPLER success by 0.6%.
- Stated depth / subset: Pruning is non-contiguous. Importance of layer \(\ell\) is one minus the average cosine similarity of its input and output hidden states; the lowest-scoring layers are removed. Table 2 reports retained language-module depths \(L = 28\) and \(L = 22\) (with 112 or 56 visual tokens). The language module is Llama-2-7B. The paper does not, in the sections read, state the unpruned layer count, so “removed 10 of 32” is not recorded. The diffusion transformer is not the pruned stack; its acceleration is temporal caching of attention and MLP features across denoising steps.
- Comparison: Closest training-free answer to “keep a subset that is not a prefix,” and it is on a diffusion VLA. The subset is the VLM language stack, chosen by cosine similarity, not a cross-attending action expert, and there is no retraining or distillation. Shallow-π later reports that this similarity score is a poor guide on π0.5, where early layers are sensitive despite high similarity.

### 4. MoLe-VLA: Dynamic Layer-skipping Vision Language Action Model via Mixture-of-Layers for Efficient Robot Manipulation

- Authors: Rongyu Zhang, Menghang Dong, Yuan Zhang, Liang Heng, Xiaowei Chi, Gaole Dai, Li Du, Yuan Du, Shanghang Zhang.
- Year: 2025 preprint; proceedings version 2026.
- Venue: AAAI proceedings, DOI [10.1609/aaai.v40i22.38945](https://doi.org/10.1609/aaai.v40i22.38945) (volume 40). Also [arXiv:2503.20384](https://arxiv.org/abs/2503.20384).
- Claim: Treating each LLM layer as an expert and activating a router-chosen subset, plus distillation from the full model, beats early exit on robot manipulation while using half the LLM layers.
- Stated depth / subset: A spatial-temporal router sets the top-\(k\) layers to run; skipped layers pass the hidden state through. Experiments fix the budget at 50% of LLM layers, including a random-skip baseline at that budget. CogKD distills the full-layer teacher into the skipping student, reweighting tokens with a learned cognition token. The paper’s reason for not using early exit is that final layers carry task semantics: consecutive OpenVLA layer outputs have cosine similarity above 90%, but the first and last layers differ a lot. Numbers disagree across versions and are not reconciled here: arXiv v2 abstract says +8% mean success and up to \(5.6\times\) less LLM compute; the AAAI abstract says +9.7% mean success and 36.8% faster inference than OpenVLA.
- Comparison: Same family of question (keep half the layers, and not only a prefix) plus distillation from the unreduced net. The layers are the VLM/LLM, the subset is input-dependent rather than a fixed mask, and the full model stays in memory. It does not shorten a flow-matching action expert.

### 5. CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation

- Authors: Qixiu Li, Yaobo Liang, Zeyu Wang, Lin Luo, Xi Chen, Mozheng Liao, Fangyun Wei, Yu Deng, Sicheng Xu, Yizhong Zhang, Xiaofan Wang, Bei Liu, Jianlong Fu, Jianmin Bao, Dong Chen, Yuanchun Shi, Jiaolong Yang, Baining Guo.
- Year: 2024 (submitted 29 Nov 2024).
- Venue: arXiv preprint (venue not verified in the fetched paper).
- arXiv: [2411.19650](https://arxiv.org/abs/2411.19650)
- Claim: A separate diffusion-transformer action module on a VLM scales smoothly with depth and width, and at matched parameter count it beats an MLP action head.
- Stated depth / subset: Table III. DiT-Small: 6 layers, embedding 384, 4 heads, 13M. DiT-Base: 12 layers, 768, 12 heads, 89M. DiT-Large: 24 layers, 1024, 16 heads, 308M. MLP-3: hidden 256, 3M. MLP-7: hidden 1024, 89M. SIMPLER ablation averages: MLP-3 50.6, MLP-7 52.5, DiT-Small 58.5, DiT-Base 62.5, DiT-Large 64.8. The DiT is conditioned on one cognition feature from the VLM; future-action count defaults to \(N = 15\).
- Comparison: This is the clean “shallower diffusion action head” scaling curve: 6 vs 12 vs 24 layers, trained as different models. It is not a subset of a 16-layer cross-attending expert, and there is no teacher-to-student distillation. Useful as the depth axis for a separate action transformer, not as a layer-mask result.

### 6. DeeR-VLA: Dynamic Inference of Multimodal Large Language Models for Efficient Robot Execution

- Authors: Yang Yue, Yulin Wang, Bingyi Kang, Yizeng Han, Shenzhi Wang, Shiji Song, Jiashi Feng, Gao Huang.
- Year: 2024.
- Venue: NeurIPS 2024. Also [arXiv:2411.02359](https://arxiv.org/abs/2411.02359).
- Claim: Most robot states can exit a multi-exit MLLM early; on CALVIN the method cuts LLM compute by \(5.2\)–\(6.5\times\) and LLM GPU memory by \(2\)–\(6\times\) without a success drop.
- Stated depth / subset: Exits are prefixes. LLM layers are split into \(N\) consecutive groups; the action is read from the first group whose action matches the previous exit within a threshold. A static size sweep on RoboFlamingo (CALVIN LH-MTLC, D→D) uses 24, 12, and 6 LLM layers; 24 layers finish only 3.2 percentage points more tasks than 6 (78.9% vs 75.7%). The action head is a lightweight LSTM over a history window, not a transformer expert.
- Comparison: Early exit of the VLM, always a prefix, with a small recurrent head. It motivates “6 layers is close to 24” for the language stack. It does not pick a non-prefix subset, and it does not change the depth of a cross-attending action expert. MoLe-VLA is the paper that argues this prefix exit throws away final-layer semantics.

### 7. π0: A Vision-Language-Action Flow Model for General Robot Control

- Authors: Physical Intelligence (Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi, James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, Ury Zhilinsky).
- Year: 2024.
- Venue: arXiv preprint (conference venue not printed in the fetched HTML). [2410.24164](https://arxiv.org/abs/2410.24164).
- Claim: A second, smaller set of weights (the action expert) on a PaliGemma backbone, trained with flow matching, is enough to turn the VLM into a cross-embodiment policy; the expert is narrowed so that the repeated denoising passes stay cheap.
- Stated depth / subset: One transformer, two weight sets, interacting only in self-attention. PaliGemma / Gemma 2B is given as width 2048, depth 18, mlp dim 16384, 18 heads, 1 KV head, head dim 256. The action expert is downsized to width 1024 and mlp dim 4096, about 300M parameters added (3.3B total). The paper does not print a separate expert depth and does not ablate depth. A non-VLM baseline (π0-small, about 470M) uses a DiT action expert that cross-attends to the observation encoder; its DiT depth is not stated in the section read. Inference uses 10 flow steps.
- Comparison: The standard “smaller action expert on a frozen-or-large VLM” design, by width rather than by dropping layers. SmolVLA cites it as the self-attention-only alternative to SmolVLA’s interleaved cross-attention. It does not say which of 18 expert layers could be removed. Shallow-π is the follow-on that cuts this family from 18 to 6.

### 8. GR00T N1: An Open Foundation Model for Generalist Humanoid Robots

- Authors: NVIDIA. Named contributor list is in Appendix A and was not copied.
- Year: 2025.
- Venue: arXiv preprint / technical report. [2503.14734](https://arxiv.org/abs/2503.14734). Conference venue not verified.
- Claim: A flow-matching diffusion transformer cross-attends to Eagle-2 VLM tokens, and reading the middle LLM layer beats reading the final layer for both speed and policy success.
- Stated depth / subset: For GR00T-N1-2B the VLM condition is the 12th LLM layer, not the last layer. The DiT alternates cross-attention to those VLM tokens with self-attention over state and noised actions, with AdaLN for the denoising step (same block pattern as Flamingo and VIMA). Action chunk horizon \(H = 16\). The paper does not state the number of DiT blocks in the architecture section. Secondary writeups say 16 DiT blocks; that number is not used here. VLM size is 1.34B of 2.2B total. Eagle-2 is a SmolLM2 + SigLIP-2 VLM, so the layer choice is on a SmolLM-family backbone.
- Comparison: Relevant to “which VLM layer should the action module see,” and the action module does cross-attend. It is one intermediate feature (layer 12), not a choice of which action-expert layers to keep, and there is no depth ablation or distillation of the DiT.

### 9. Skipping Computations in Multimodal LLMs

- Authors: Mustafa Shukor, Matthieu Cord.
- Year: 2024.
- Venue: arXiv preprint. [2410.09454](https://arxiv.org/abs/2410.09454).
- Claim: Whole transformer blocks in an MLLM can be skipped on a fixed interval, and skipping should start later; on VQA, skipping up to 33% of blocks keeps more than 90% of the original score.
- Stated depth / subset: Skip whole blocks from a start layer \(sl\) with interval \(I\) (the running example is \(sl = 0\), \(I = 2\), which drops every other block). They also try skipping only the FFN or only self-attention inside the block; dropping whole blocks works best, dropping self-attention hurts most. Starting at layer 8 beats starting early, especially when half the blocks are skipped. Training while skipping half the blocks, or dropping 70% of the weights, is reported to recover 97% of the original performance. The models are MLLMs (including an extension to LLaVA-1.5), not robot policies.
- Comparison: This is the method SmolVLA cites for its “skip every second VLM layer” row, and it is the VLM result that says early layers matter more than late ones under interval skipping. It is not a robot policy and not an action expert. Mark it as the VLM ancestor, not as a peer of the 8-of-16 expert masks. SmolVLA’s own Table 8 then finds that a VLM prefix beats this every-other-layer pattern.

### 10. TinyVLA: Towards Fast, Data-Efficient Vision-Language-Action Models for Robotic Manipulation

- Authors: Junjie Wen, Yichen Zhu (co-first), Jinming Li, Minjie Zhu, Zhibin Tang, Kun Wu, Zhiyuan Xu, Ning Liu, Ran Cheng, Chaomin Shen, Yaxin Peng, Feifei Feng, Jian Tang.
- Year: 2024 preprint; manuscript accepted 6 Feb 2025.
- Venue: arXiv preprint [2409.12514](https://arxiv.org/abs/2409.12514). The fetched HTML has an IEEE-style acceptance note (editor Markus Vincze) and does not print the journal name, so the venue name is not verified.
- Claim: A compact Pythia-based VLM (family from about 70M to 1.4B; released checkpoints near 400M, 700M, and 1.3B) with a diffusion-policy action decoder, LoRA-tuned, is faster and more data-efficient than OpenVLA at similar or better success.
- Stated depth / subset: None for the diffusion decoder. The paper says the head is a DDPM diffusion policy conditioned on pooled VLM embeddings, robot state, and a three-layer MLP, and that trainable parameters are about 5% of the transformer via LoRA. It does not state the diffusion transformer’s layer count or hidden size.
- Comparison: Included because it is a smaller VLM plus a separate diffusion action head. It is not a layer-subset or expert-distillation result, and no decoder depth can be cited from the sections that were opened.

## Could not verify

- FFN fusion inside a VLA or an action expert. Queries that combined “FFN fusion” with VLA or action-expert language did not return a robot paper that sums or merges FFNs across depth. The named method is an LLM paper only: Akhiad Bercovich, Mohammad Dabbah, Omri Puny, and coauthors, “FFN Fusion: Rethinking Sequential Computation in Large Language Models,” NeurIPS 2025, [arXiv:2503.18908](https://arxiv.org/abs/2503.18908). It parallelizes consecutive FFNs after attention layers are removed, on Llama-class language models (49B–253B). Treat it as a non-robotics ancestor if the poster uses the name. Hits that look similar are mixture-of-experts FFNs, which add experts rather than fuse layers: SmolVLA-MoE ([arXiv:2610.30732](https://arxiv.org/abs/2610.30732)) and “Expertise need not monopolize” ([arXiv:2510.14300](https://arxiv.org/abs/2510.14300)). Those were not read past the abstract and are not layer-dropping papers.
- A paper that keeps a fixed early, late, spread, or alternating subset of a SmolVLA-style cross-attending action expert. Not found. Shallow-π’s uniform subsample and sensitivity order are the nearest substitutes.
- Distillation of a deep action expert into a shallower one where the VLM depth stays put. Shallow-π distills, but it shortens VLM and action head together. MoLe-VLA distills, but the student skips LLM layers dynamically. No paper was found that matches BriskVLA’s “frozen 16-layer VLM, 16-layer expert teacher, 8-layer expert student.”
- GR00T DiT depth. Blog and code summaries say 16 blocks. The architecture section of [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) does not, so the number is omitted above.
- PaliGemma or SmolVLM papers whose main result is which of their own layers to drop. Not found as a standalone study. The usable VLM-layer results are SmolVLA Table 8 (on SmolVLM-2), GR00T’s choice of Eagle-2 layer 12 (Eagle-2 is SmolLM2-based), and Shukor and Cord 2024 on MLLMs generally.
- Tang et al., CVPR 2023, “You Need Multiple Exiting: Dynamic Early Exiting for Accelerating Unified Vision Language Model,” is cited by SmolVLA for layer skipping. The paper was not opened, so none of its layer counts are recorded.
- Generic LLM pruning (ShortGPT, SLEB, “unreasonable ineffectiveness of deeper layers”) did not turn up as a method a VLA paper applies. Left out on purpose. Shukor and Cord 2024 is the one non-robot ancestor kept, because SmolVLA uses it.
- SpecPrune-VLA ([arXiv:2509.05614](https://arxiv.org/abs/2509.05614)) and FastOPD ([arXiv:2610.02832](https://arxiv.org/abs/2610.02832)) appeared in search. SpecPrune-VLA was not read far enough to cite. FastOPD is few-step / on-policy distillation, which is the other poster topic, not expert depth.
