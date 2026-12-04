# Fewer denoising or integration steps

Scope: primary pages only (arXiv HTML/abs, one proceedings page, one AAAI DOI page). Poster timings for BriskVLA (417 ms, 108 ms, 258 ms) are the student project's measurements. They are not claims from the SmolVLA paper.

Ranking is by how directly a paper speaks to cutting a flow-matching / denoising loop on a visuomotor or vision-language-action policy, especially a 10-step action expert taken down to 1 step. Ten papers are ranked. RDT-1B is fully verified and listed after the cut because it is a solver change on a diffusion foundation model, not distillation of a flow action expert. CogACT is not ranked: it states an inference step count and does not claim a reduction.

Background image-generation methods (consistency models, consistency trajectory models, consistency flow matching, DDIM) were not opened. They appear only as the method a robot paper says it builds on.

## SmolVLA denoising steps and action expert

### Takeaway

The SmolVLA paper fixes flow-matching inference at 10 steps, trains a separate action expert on a frozen VLM, and does not report an ablation that changes the number of denoising or integration steps. Its speed ablations are about VLM layer skipping and about how often a new action chunk is computed.

### Cited Findings

- Authors on the arXiv HTML: Mustafa Shukor, Dana Aubakirova, Francesco Capuano, Pepijn Kooijmans, Steven Palma, Adil Zouitine, Michel Aractingi, Caroline Pascal, Martino Russi, Andres Marafioti, Simon Alibert, Matthieu Cord, Thomas Wolf, Remi Cadene. Affiliations named there: Hugging Face, Sorbonne University, valeo.ai, École Normale Supérieure Paris-Saclay. Core team marked on the page: Shukor, Aubakirova, Capuano, Cadene. Year 2025 from the arXiv id. Venue not stated on the page read. arXiv:2506.01844. https://arxiv.org/abs/2506.01844
- "The action expert is trained with flow matching to output chunks of \(n=50\) actions. ... During inference, the flow matching is fixed to 10 steps. We train only the action expert module, keeping the VLM frozen. Our main model contains 450 million parameters, with approximately 100 million dedicated to the action expert. We use only the first 16 layers of the large language model (LLM) within the VLM." Experimental setup, same page.
- The action expert \(\mathbf{v}_\theta\) is a conditional flow-matching transformer. The paper says it interleaves cross-attention and self-attention, uses hidden size \(0.75\times d\), and is trained to match \(\mathbf{u}(\mathbf{A}_t^\tau\mid\mathbf{A}_t)=\epsilon-\mathbf{A}_t\) with \(\mathbf{A}_t^\tau=\tau\mathbf{A}_t+(1-\tau)\epsilon\). It samples \(\tau\) from a Beta distribution "in keeping with Black et al. (2024)." Flow-matching action expert section, same page.
- Layer skipping is a VLM-depth choice, not a denoising-step choice: "we find setting \(N\) to half the total layers (\(N=L/2\)) offers a good tradeoff between speed and performance, effectively halving the LLM and action expert's computational cost." "Faster inference through layer skipping," same page. Table 8 is "Skipping VLM layers."
- Chunking is a separate axis. Table 12 caption: "A chunk size between 10 and 50 strikes a good balance between action prediction frequency and performance." Table 13 caption: "Action execution steps. Sampling new observations more frequently (e.g., every 1 or 10 steps) significantly improves performance." Those "steps" are executed control steps between observations, not flow-matching steps. Real-world eval uses synchronous inference: a new observation is taken only after the full chunk is executed. Same page.

### Inferences

- A slide can say the SmolVLA paper itself uses 10 flow-matching steps and does not publish a 10-to-1 step ablation. BriskVLA's 1-step timing is a project measurement, not a SmolVLA-paper result.
- The paper's phrase about halving action-expert compute refers to using the first half of the VLM layers. That is the layer-dropping literature, not this note's topic. The page does not state a separate action-expert depth of 16. It states that the VLM LLM is cut to its first 16 layers.

### Gaps

- No sentence was found that varies `num_steps` or reports success versus 1, 2, or 5 flow-matching steps.
- Appendix latency for the action expert versus the VLM was not extracted. The page does not give the 417 ms / 108 ms / 258 ms figures.

## Diffusion Policy DDPM and DDIM step counts

### Takeaway

Chi et al. state two different inference step counts. The real-time-control section says DDIM with 100 training iterations and 10 inference iterations. The appendix says real-world DDIM uses 16 inference iterations. Simulation uses 100 iDDPM iterations for both training and inference. Do not collapse these into one "100 to 10" fact.

### Cited Findings

- Full title: Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. Authors as named on the arXiv HTML and the IJRR page: Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, Shuran Song. RSS 2023, cited with DOI 10.15607/RSS.2023.XIX.026 in the Consistency Policy bibliography (https://arxiv.org/html/2405.07503). Also International Journal of Robotics Research, 2025: https://journals.sagepub.com/doi/full/10.1177/02783649241273668. arXiv:2303.04137, text read from https://arxiv.org/html/2303.04137v2.
- Section "Accelerating Inference for Real-time Control": "using DDIM with 100 training iterations and 10 inference iterations enables 0.1s inference latency on an Nvidia 3080 GPU."
- Appendix hyperparameter section: "On simulation benchmarks, we used the iDDPM algorithm with the same 100 denoising diffusion iterations for both training and inference. We used DDIM on realworld benchmarks to reduce the inference denoising iterations to 16 therefore reducing inference latency." The hyperparameter table lists D-iters train 100 and D-iters eval 100 for the simulation tasks shown (Lift, Can, Square, Transport, ToolHang, Push-T).
- The same 10-iteration sentence and the same 16-iteration appendix sentence appear on the IJRR page linked above. The two statements are both in the paper. They are not a transcription error from one source.
- Consistency Policy later describes Diffusion Policy as "evaluated using 100 denoising steps" and, in its own experimental setup, as "100 steps of DDPM and 15 steps of DDiM." That 15 is Prasad et al.'s description of their baseline, not a third number written by Chi et al.

### Inferences

- The only reduction Chi et al. state with both numbers in one sentence is 100 training iterations to 10 DDIM inference iterations (latency claim) and, separately, 100 to 16 on real-world benchmarks (appendix). Simulation in the appendix is 100 to 100.
- This is fewer sampler steps of a trained diffusion policy. It is not consistency distillation and not a VLA flow-matching action expert.

### Gaps

- The paper does not report a 1-step DDIM success rate. OneDP later reports that experiment on its own reimplementation.

## Few-step distillation and consistency policies

### Takeaway

Four 2024–2025 robot papers train or distill a visuomotor policy so that 1 step (or 1 and 3 steps) replaces a multi-step diffusion or flow sampler. None of them is a SmolVLA or \(\pi_0\) action expert. The closest experimental analogue to "do not just set the step count to 1" is OneDP: its DDIM 1-step baseline scores 0, while the distilled 1-step policy does not.

### Cited Findings

Papers below are also the ranked entries. Each comparison sentence is about BriskVLA's 10-step flow-matching action expert, not about image generation.

#### 3. One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation

- Authors: Zhendong Wang, Zhaoshuo Li, Ajay Mandlekar, Zhenjia Xu, Jiaojiao Fan, Yashraj Narang, Linxi Fan, Yuke Zhu, Yogesh Balaji, Mingyuan Zhou, Ming-Yu Liu, Yu Zeng. Year 2024. Venue not stated on the abs page (arXiv preprint). arXiv:2410.21257. https://arxiv.org/abs/2410.21257
- Claim: distills a pretrained diffusion policy into a one-step action generator by minimizing a KL divergence along the diffusion chain, and reports that this raises action-prediction frequency from 1.5 Hz to 62 Hz. Abstract, same page.
- Stated step counts, read from the paper's Robomimic tables and the accompanying text: DDPM sampling uses 100 timesteps (NFE 100); DDIM uses 10 timesteps (NFE 10) and also 1 timestep (NFE 1). The 1-step DDIM row is 0.000 success on every listed task. OneDP-D and OneDP-S use NFE 1. Under EDM, the paper also reports Diffusion Policy at 35, 19, and 1 NFE, corresponding to what it calls 100 DDPM steps, 10 DDIM steps, and 1 step with a second-order sampler, and Consistency Policy at NFE 1 and NFE 3. Real-world text: "For DP, we follow Chi et al. (2023) to use DDIM (10 steps)."
- Comparison: this is the clearest published "multi-step diffusion policy distilled to 1 step, and naive 1-step sampling fails" result. It is not a flow-matching VLA. The teacher is a CNN diffusion policy (U-Net plus ResNet-18), not a 16-layer action expert cross-attending to a frozen VLM. The stated 10-to-1 contrast is DDIM 10 versus distilled NFE 1, plus a separate 100-to-1 DDPM contrast. Both pairs are in the paper.

#### 4. Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation

- Authors: Aaditya Prasad, Kevin Lin, Jimmy Wu, Linqi Zhou, Jeannette Bohg. RSS 2024, proceedings page https://www.roboticsproceedings.org/rss20/p071.html. arXiv:2405.07503. https://arxiv.org/abs/2405.07503. Text read from https://arxiv.org/html/2405.07503.
- Claim: a Consistency Policy is distilled from a pretrained Diffusion Policy by enforcing self-consistency along the teacher's probability-flow ODE, using an adaptation of the consistency trajectory model objective, and the paper evaluates a 1-step and a 3-step inference procedure. Abstract and Section III, same HTML.
- Stated step counts: Table I reports CP at NFE 1 and NFE 3. The paper says it is comparing against Diffusion Policy "evaluated with 100 steps of DDPM and 15 steps of DDiM," then divides those by ParaDiGMS speedups and prints NFE 27 and NFE 9 in Table I. Table III wall-clock on a P5000, Robomimic Square: DDPM NFE 100 at 110 ms, DDiM NFE 15 at 11 ms, CP NFE 1 at 1 ms, CP NFE 3 at 2 ms. Real-world baseline is "the faster and more realistic DDiM variant of Diffusion Policy, which uses 15 steps." The paper says Consistency Policy "requires 15x fewer forward passes than DDiM" and measures "about an order of magnitude" faster inference than the fastest baseline, with "~9x lower latency" than that 15-step DDiM on the laptop tasks.
- Comparison: same problem family as BriskVLA (fewer denoising evaluations of a visuomotor policy, via distillation rather than by shortening the sampler). Not a direct comparison: the teacher is an EDM diffusion policy, the student is a consistency model, and the step pairs the paper itself emphasizes are 1 and 3 versus 100-step DDPM and 15-step DDiM. It does not study a \(\pi_0\)-style flow-matching action expert or a frozen VLM.
- Background method, not opened: Kim et al. consistency trajectory models, cited by this paper as the distillation objective. Song et al. consistency models are cited as the single/few-step image-generation method being adapted.

#### 5. ManiCM: Real-time 3D Diffusion Policy via Consistency Model for Robotic Manipulation

- Authors on the HTML: Guanxing Lu, Zifeng Gao, Tianxing Chen, Wenxun Dai, Ziwei Wang, Wenbo Ding, Yansong Tang. Lu and Gao marked equal contribution; Tang corresponding. Year: abs page says submitted 2024-06-03; latest version noted there as v4 on 2026-08-18. Venue not stated on the pages read (arXiv preprint). arXiv:2406.01586. https://arxiv.org/abs/2406.01586. Text read from https://arxiv.org/html/2406.01586.
- Claim: consistency distillation in the action space, conditioned on a point cloud, so the policy "can generate robot actions in only one-step inference," with about a 10× average inference-speed increase over the prior 3D diffusion policy while success stays competitive. Abstract, same page.
- Stated step counts: "our experiments are conducted using 100 training time steps. The teacher model employed in our experiments uses DDIM with an inference step of 10." The body also describes a "4-step inference version of ManiCM" and says the method "accelerates the runtime efficiency by \(\sim 57\times\) when the teacher is a DDIM with 50 inference steps." Table III's arrow is defined as DDIM skipping from the training step count to \(k\) inference steps. Both DP3 and ManiCM rows are labeled \((100\rightarrow 10)\) and \((1000\rightarrow 50)\). That label matches the caption's DDIM-skip notation; the prose still says ManiCM's own generation is one-step (and, separately, that a 4-step variant exists). Do not read the table label as "ManiCM uses 10 inference steps."
- Comparison: closest 3D-manipulation consistency distillation, and the teacher inference count they emphasize is 10 DDIM steps. It is not SmolVLA: point-cloud DP3-style diffusion, not a VLM plus flow-matching action expert, and not an Euler integration of a flow field.

#### 6. FlowPolicy: Enabling Fast and Robust 3D Flow-based Policy via Consistency Flow Matching for Robot Manipulation

- Authors on the HTML: Qinglun Zhang, Zhen Liu, Haoqiang Fan, Guanghui Liu, Bing Zeng, Shuaicheng Liu. AAAI 2025, DOI https://doi.org/10.1609/aaai.v39i14.33617. arXiv:2412.04987. Text read from https://arxiv.org/html/2412.04987v2.
- Claim: conditional consistency flow matching on 3D point clouds "enabling the model to derive task execution policies in a single inference step," with a \(7\times\) increase in inference speed against prior 3D methods. Abstract, same page. Table 1: FlowPolicy NFE 1, average 19.9 ms; DP NFE 10; DP3 NFE 10; Simple DP3 NFE 10. The paper says this "does not require numerical simulation or distillation."
- Stated step reduction: the paper puts NFE 1 next to NFE 10 for DP and DP3. It does not say it distilled a 10-step teacher into a 1-step student. The 10-versus-1 pair is a comparison of inference budgets across methods.
- Comparison: nearest flow-matching (rather than DDPM) one-step policy, and the baseline budget is 10 function evaluations, which matches BriskVLA's default count numerically. Not direct: 3D point-cloud manipulation, consistency-flow training from scratch, no VLM, and no experiment that takes a trained 10-step Euler expert and changes only the step count.
- Background method, not opened: Yang et al. 2024 consistency flow matching, cited as the straight-line flow objective.

#### 7. One Step Diffusion via Shortcut Models

- Authors on the HTML: Kevin Frans, Danijar Hafner, Sergey Levine, Pieter Abbeel (UC Berkeley). Year 2024 from the arXiv id. Venue not stated on the HTML read (arXiv preprint). arXiv:2410.12557. https://arxiv.org/abs/2410.12557.
- This is a general generative-model paper. Section 5.5 is the robot-policy experiment. Mark the rest of the paper as background method, not a robot-policy comparison.
- Claim, Section 5.5: "The original work uses 100 denoising steps, and we aim to reduce inference to one step by training a shortcut model instead," on Diffusion Policy's Push-T and Transport tasks, with a flow-matching target plus a step-size condition. The table states Diffusion Policy at 100 steps (Push-T 0.95, Transport 1.00) and at 1 step (0.12 and 0.00), and Shortcut Policy at 1 step (0.87 and 0.80).
- Stated reduction: 100 to 1, both numbers in the paper, for those two tasks.
- Comparison: same "1-step policy versus 100-step Diffusion Policy" question, and the shortcut is trained in one phase rather than distilled from a frozen teacher. Not a VLA, not a 10-step flow action expert, and the image-generation sections are out of scope. No 10-step budget is stated for this robot experiment.

### Inferences

- Naive one-step sampling of a multi-step diffusion policy is reported as a failure by OneDP (0 success at DDIM NFE 1) and by the shortcut paper (Diffusion Policy at 1 step: 0.12 and 0.00). Distillation, consistency training, or shortcut training is what those papers use to make 1 step work.
- None of these papers fine-tune or distill SmolVLA's or \(\pi_0\)'s action expert.

### Gaps

- No opened paper distills a 10-step flow-matching VLA action expert into a 1-step expert.
- Mean-flow policies: no robotics paper under that name was opened. See Could not verify.

## VLA and flow-matching inference step counts

### Takeaway

\(\pi_0\) states 10 Euler steps and is the architecture SmolVLA cites. GR00T N1 states 4 Euler steps and does not describe distillation. RDT-1B states a sampler reduction from 100 to 5, with a conflicting training-step count of 1000 in the appendix. CogACT states 10 DDIM inference steps and does not state a reduction. No opened VLA paper distills its action expert from a multi-step teacher into a 1-step student.

### Cited Findings

#### 2. \(\pi_0\): A Vision-Language-Action Flow Model for General Robot Control

- Authors on the arXiv HTML, Physical Intelligence: Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi, James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, Ury Zhilinsky. Year 2024. SmolVLA's bibliography lists it as an arXiv preprint; no venue was printed on the \(\pi_0\) HTML that was read. arXiv:2410.24164. https://arxiv.org/abs/2410.24164. Text read from https://arxiv.org/html/2410.24164v4.
- Claim: a separate action expert produces continuous action chunks by conditional flow matching on top of a PaliGemma VLM. "We use 10 integration steps (corresponding to \(\delta=0.1\)) in our experiments." The integrator is forward Euler from \(\tau=0\) to \(\tau=1\). Action chunk horizon \(H=50\). The VLM is PaliGemma (about 3B); the action expert adds about 300M, for 3.3B total.
- The appendix says inference "requires multiple forward passes of the action expert," so the expert is downsized to width 1024 and mlp_dim 4096. Prefix tokens can be cached; the action suffix is recomputed each integration step. The Gemma backbone configuration is given as depth 18. The sentence that downsizes the expert does not restate a depth. Do not treat 18 as the action-expert depth.
- The same appendix sets the training-time Beta schedule with \(s=0.999\), "which allows for \(\delta>1/1000\), or up to 1,000 integration steps." The experiments still use 10. No table varying the inference step count was found.
- Comparison: this is the direct parent of SmolVLA's 10-step flow-matching action expert (SmolVLA cites Black et al. 2024 for the Beta time sampling and the flow objective). It is not a fewer-steps method. It does not distill the expert, and it does not report a 10-to-1 or 10-to-4 ablation. BriskVLA's 1-step condition is outside what \(\pi_0\) measured.

#### 9. GR00T N1: An Open Foundation Model for Generalist Humanoid Robots

- Author line on the PDF: NVIDIA, with the full contributor list deferred to Appendix A. Appendix A.1 model-training core contributors named there: Scott Reed, Ruijie Zheng, Guanzhi Wang, Johan Bjorck, Joel Jang, Ao Zhang, Jing Wang, Yinzhen Xu, Fengyuan Hu, Seonghyeon Ye, Zongyu Lin, Jiannan Xiang, Loic Magne, Zhiding Yu, Zhiqi Li. That is not the full author list. Year 2025. Venue not stated on the pages read (arXiv preprint). arXiv:2503.14734. https://arxiv.org/abs/2503.14734.
- Claim: a VLM (System 2) plus a diffusion transformer (System 1) trained with action flow matching. The loss matches the vector field \(\epsilon-A_t\), the same sign convention as SmolVLA. "In practice, we found \(K=4\) inference steps to work well across all embodiments." Integration is forward Euler with step \(1/K\). Action chunk \(H=16\). The DiT alternates cross-attention to VLM tokens and self-attention on state and noised actions. The paper contrasts this cross-attention with \(\pi_0\)'s mixture-of-experts. No distillation of the action module is described.
- Stated step count: \(K=4\). The paper does not say it reduced \(K\) from 10, or from any other number, to 4.
- Comparison: same VLA recipe as BriskVLA (frozen-or-fine-tuned VLM features, flow-matching action transformer, Euler steps, action chunk). The published operating point is 4 steps rather than 10, chosen because it "work[ed] well," not because a multi-step teacher was distilled. Not a 10-to-1 study.

#### Additional verified paper, not in the top 10: RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation

- Authors on the HTML: Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, Jun Zhu (Tsinghua). Year 2024. Venue not stated on the HTML read (arXiv preprint). arXiv:2410.07864. https://arxiv.org/abs/2410.07864. Text read from https://arxiv.org/html/2410.07864v2.
- Claim: a diffusion-transformer foundation model for language-conditioned bimanual manipulation. "For real-time inference, we adopt DPM-Solver++ ... It can reduce the diffusion steps required to sample an action chunk from 100 steps to 5 steps," reported with an action-chunk rate of 6 Hz on an RTX 4090.
- Conflicting training-step sentence in the appendix: "During the training stage, we use the DDPM scheduler ... and a step number of 1000. During the sampling stage, we utilize the DPM-Solver++ ... and a sampling step number of 5." The main text says 100 to 5. The appendix says training uses 1000 steps and sampling uses 5. Both are in the paper. Do not pick one silently.
- Comparison: a VLA-scale diffusion policy that publishes a fewer-step sampler (DPM-Solver++, not consistency distillation and not a change of Euler steps inside a flow-matching expert). Less direct than OneDP or Consistency Policy for BriskVLA's 10-to-1 flow expert. Kept out of the top 10 because of that, and because the 100-versus-1000 training count is unresolved. Chunking remark in the same paper: predicting an action chunk "alleviate[s] error accumulation over time by reducing number of decisions in a task (Zhao et al., 2023)." That sentence is about decisions per task, not about denoising steps.

#### CogACT, verified step count, not ranked

- Full title: CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation. Author block on the HTML (affiliations are interleaved, so this is the name list as printed, not a cleaned PDF author line): Qixiu Li, Yaobo Liang, Zeyu Wang, Lin Luo, Xi Chen, Mozheng Liao, Fangyun Wei, Yu Deng, Sicheng Xu, Yizhong Zhang, Xiaofan Wang, Bei Liu, Jianlong Fu, Jianmin Bao, Dong Chen, Yuanchun Shi, Jiaolong Yang, Baining Guo. Tsinghua University and Microsoft Research Asia are the affiliations printed. Year 2024 from the arXiv id. Venue not verified. arXiv:2411.19650. https://arxiv.org/abs/2411.19650. Text read from https://arxiv.org/html/2411.19650.
- "During inference, we employ DDIM sampling with 10 sampling steps and a classifier-free guidance (CFG) coefficient of 1.5." Appendix implementation details.
- Training sentence: "The model is trained with a batch size of 256 and 8 diffusion steps per sample." The page does not say that 8 is a teacher step count being reduced to 10. No reduction is claimed. Not a distillation paper. Included only because the question asked which VLAs state an inference step count: this one states 10 DDIM steps.

### Inferences

- Published flow-matching VLAs that state an inference budget use 10 (\(\pi_0\), SmolVLA) or 4 (GR00T N1). None of those three pages describes distilling the action expert to fewer steps.
- RDT is the opened VLA that states a numerical sampler reduction. It is DPM-Solver++ on a diffusion transformer, and its own 100-versus-1000 wording should be quoted rather than smoothed.

### Gaps

- \(\pi_0\) Appendix A-D is cited by the paper for per-component inference time. Those timings were not copied out.
- GR00T action-expert depth and a \(K\) ablation table were not found.
- No search hit that was opened shows a VLA distilling a multi-step flow action expert into one step.

## Action chunking versus denoising steps

### Takeaway

Action chunking and parallel decoding reduce how many policy calls or autoregressive token passes happen per second of robot time. They do not by themselves reduce the number of denoising or Euler steps inside one policy call. OpenVLA-OFT is a real paper and does both things: its recommended recipe is one forward pass plus a chunk, and a separate diffusion variant sweeps DDIM test steps from 50 down to 1, where 1-step success on LIBERO-Long falls to 0.

### Cited Findings

#### 10. Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success (OpenVLA-OFT)

- Authors: Moo Jin Kim, Chelsea Finn, Percy Liang (Stanford). Year 2025. The HTML uses RSS-style section numbering; a proceedings venue was not printed on the page read (arXiv preprint; venue not verified). arXiv:2502.19645. https://arxiv.org/abs/2502.19645. Text read from https://arxiv.org/html/2502.19645.
- Claim: the OFT recipe is parallel decoding, action chunking, continuous actions, and L1 regression. "Parallel decoding ... reduces action generation from \(D\) sequential passes to a single pass." For chunk size \(K\), the model predicts \(KD\) actions in one forward pass. On LIBERO, \(K=8\). Throughput goes from 4.2 Hz (OpenVLA) to 108.8 Hz with parallel decoding and chunking, described as a \(26\times\) speedup. Latency for the chunked model is 0.0735 s versus 0.2396 s, so the large factor is actions per second, not a 26× shorter forward pass.
- This part is chunking and parallel token decoding. It cuts receding-horizon / autoregressive control work. It is not fewer denoising steps. The recommended OFT policy is L1, one network evaluation, no diffusion loop.
- Separate diffusion ablation, Table II, DDIM at test time, LIBERO-Long success: \(T_{\text{train}}=50, T_{\text{test}}=50\) success 91.1%; \(T_{\text{test}}=10\) success 91.0%; \(T_{\text{test}}=5\) success 90.0%; \(T_{\text{test}}=2\) success 85.7%; \(T_{\text{test}}=1\) success 0.0. The paper says success decreases with fewer denoising steps and that the 1-step diffusion variant fails. It explicitly compares those budgets with "diffusion and flow matching methods that use 5-10 steps at inference time."
- Comparison: the diffusion rows are the VLA evidence that shortening DDIM from 50 to 10 or 5 can keep most of the success, and that 1 step without a distillation objective does not, on this benchmark. That is relevant to BriskVLA's 1-step condition, and it is a negative result about naive step reduction, not a distilled flow expert. The OFT system BriskVLA would be compared with for speed is the L1 chunked policy, which removed the denoising loop by changing the learning objective rather than by distilling it. Chunking here changes how many control steps one forward pass covers (\(K=8\)), which is the same family of idea as SmolVLA's chunk of 50, not the 10-to-1 Euler loop.

#### SmolVLA and Diffusion Policy on chunking

- SmolVLA, same URL as above: real-world evaluation executes the full chunk before the next observation (synchronous inference). Table 12 varies chunk size, not the flow-matching step count. Table 13 varies how often a new observation is sampled (every 1 or 10 executed actions). Both change closed-loop replanning. Neither is a denoising-step ablation.
- Diffusion Policy's hyperparameter table has separate columns for prediction horizon \(T_p\), execution horizon \(T_a\), and D-iters eval. That is enough to say the paper treats chunk horizons and denoising iterations as different hyperparameters. The definition of how many actions are executed before replanning was not re-derived beyond those column names and the action-sequence discussion.

#### ACT

- Not opened. SmolVLA's bibliography gives: Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn, "Learning fine-grained bimanual manipulation with low-cost hardware," arXiv:2304.13705, 2023. RDT and SmolVLA cite that paper for action chunks and for fewer decisions per task. No step count from ACT itself is reported here.

### Inferences

- On a related-work slide, chunking (ACT, SmolVLA synchronous chunk execution, OpenVLA-OFT \(K=8\)) should be labeled as fewer policy queries per unit time. The denoising-step column is a different axis. OpenVLA-OFT is the paper that measures both axes, and its 1-step diffusion cell is a failure (0% LIBERO-Long).

### Gaps

- ACT's own wording on control frequency was not checked. The PDF was not opened.

## Ranked comparison to BriskVLA

Directness is "does this paper change the number of denoising or integration steps of a visuomotor or VLA policy, and how close is that policy to a 10-step flow-matching action expert."

1. SmolVLA (Shukor et al., 2025, arXiv:2506.01844). The policy BriskVLA measures. States 10 flow-matching steps, frozen VLM, separate action expert, chunk of 50. No published step ablation. Not a method that reduces steps.
2. \(\pi_0\) (Black et al., 2024, arXiv:2410.24164). Same 10-step Euler flow-matching action expert, with prefix KV cache. States 10 and mentions that the training schedule would allow up to 1000 integration steps. Does not distill and does not ablate the inference budget. The architectural baseline for "10 steps," not a fewer-steps result.
3. One-Step Diffusion Policy (Wang et al., 2024, arXiv:2410.21257). Distills to NFE 1. States DDPM 100, DDIM 10, and DDIM 1, and the DDIM 1-step policy scores 0 while OneDP at 1 step does not. Closest evidence that a 10-step diffusion sampler cannot be set to 1 step without a distillation objective. CNN diffusion policy, not a VLA flow expert.
4. Consistency Policy (Prasad et al., RSS 2024, arXiv:2405.07503). Distills a diffusion policy to 1 or 3 function evaluations. Step pairs are against 100-step DDPM and 15-step DDiM in their setup. Visuomotor, not a VLM action expert.
5. ManiCM (Lu et al., arXiv:2406.01586, venue not verified). One-step consistency distillation; teacher uses 10 DDIM inference steps; 100 training timesteps; a 4-step student is also described. 3D point-cloud diffusion, not flow-matching VLA. Table label \((100\rightarrow 10)\) is the paper's DDIM-skip notation and should not be quoted as ManiCM's inference depth.
6. FlowPolicy (Zhang et al., AAAI 2025, arXiv:2412.04987). One-step consistency flow matching compared with DP and DP3 at NFE 10. States 1 versus 10 as inference budgets of different methods. Does not distill a 10-step teacher. Not a VLA.
7. Diffusion Policy (Chi et al., RSS 2023 and IJRR 2025, arXiv:2303.04137). States 100 training iterations to 10 DDIM inference iterations in the latency section, and 100 to 16 for real-world DDIM in the appendix. Simulation appendix is 100 for train and eval. Sampler reduction without retraining. The source of the "10-step" diffusion-policy budget later papers inherit. Not a flow-matching VLA and not 10 to 1.
8. Shortcut models, robot section only (Frans et al., 2024, arXiv:2410.12557). States 100 to 1 on Push-T and Transport. General image-generation paper; the robot section is the relevant part. One-phase shortcut training, not a VLA action expert.
9. GR00T N1 (NVIDIA, 2025, arXiv:2503.14734). VLA flow-matching DiT, \(K=4\) Euler steps, chunk 16, cross-attention to the VLM. States 4, not a reduction from 10, and no distillation.
10. OpenVLA-OFT (Kim, Finn, Liang, 2025, arXiv:2502.19645). Two different mechanisms. Parallel decoding plus \(K=8\) chunking cuts autoregressive passes and closed-loop queries; the released recipe is L1, not a denoiser. The diffusion variant states test-time DDIM steps 50, 10, 5, 2, and 1, with LIBERO-Long success 91.1, 91.0, 90.0, 85.7, and 0.0. The 1-step cell is the VLA warning against dropping steps with no distillation. It is not a distilled flow-matching action expert.

Just outside this cut: RDT-1B (Liu et al., 2024, arXiv:2410.07864) states 100 to 5 with DPM-Solver++ and, in the appendix, training with 1000 DDPM steps and sampling with 5. Solver acceleration for a diffusion foundation model.

## Could not verify

- SmolVLA ablation of flow-matching steps (1, 2, 5, or any value other than the fixed 10). Searched the arXiv HTML. Not found.
- A published distillation of SmolVLA's, \(\pi_0\)'s, or GR00T N1's action expert to fewer Euler steps. Not found in the pages opened.
- Mean-flow robot policies. Searched via shortcut-model and one-step diffusion-policy queries. No paper under the mean-flow name was opened.
- ACT, Zhao et al. 2023, arXiv:2304.13705. Citation and title taken from SmolVLA's bibliography. The ACT PDF was not opened, so no ACT-specific control-frequency number is reported.
- Adaflow. FlowPolicy's table cites it with a non-fixed NFE. The Adaflow paper was not opened.
- Classifier-Free Shortcut Diffusion Policy, arXiv:2504.09927. Search snippet of the abstract says one or a few sampling steps and nearly \(5\times\) acceleration versus DDIM Diffusion Policy. The body was not read, so no paired step reduction is recorded.
- Hybrid Consistency Policy, arXiv:2510.26670. Search snippet of the abstract says 25 SDE steps plus one consistency jump versus an 80-step DDPM teacher. Tables were not read.
- FRMD, arXiv:2503.02048. Abstract snippet says one-step consistency-distilled movement primitives. Baseline step count was not confirmed in the body.
- "Imitation Learning Policy based on Multi-Step Consistent Integration Shortcut Model," arXiv:2510.19356. Abstract snippet only. Not read.
- CogACT inference code default `num_ddim_steps = 10` on GitHub. Not used. The paper's own appendix already states 10 DDIM steps. The training phrase "8 diffusion steps per sample" was not interpreted as a step reduction.
- Song et al. consistency models, Kim et al. consistency trajectory models, Yang et al. consistency flow matching, and the original DDIM paper. Not opened. They are background methods named by the robot papers above.
- Venues not printed on the pages read, so left as arXiv preprint: SmolVLA, \(\pi_0\), OneDP, ManiCM, Shortcut Models, GR00T N1, RDT-1B, OpenVLA-OFT, CogACT.
- \(\pi_0\) per-module inference times in Appendix A-D. The paper points at that appendix; the numbers were not extracted.
- Whether GR00T's action DiT depth equals the VLM depth. Not stated in the section that sets \(K=4\).
