# Background citations for SmolVLA

Scope: bibliographic facts for a related-work slide. Every paper below is labeled **background**. None of these notes is about fewer denoising steps or layer dropping.

Sources read: SmolVLA arXiv HTML/PDF text for [2506.01844](https://arxiv.org/abs/2506.01844) (v1, submitted 2025-06-02); OpenVLA arXiv HTML [2406.09246v3](https://arxiv.org/html/2406.09246v3) and PMLR [v270/kim25c](https://proceedings.mlr.press/v270/kim25c.html); Octo arXiv HTML [2405.12213](https://arxiv.org/abs/2405.12213) and RSS XX [p090](https://www.roboticsproceedings.org/rss20/p090.html); Diffusion Policy arXiv HTML [2303.04137](https://arxiv.org/abs/2303.04137), RSS XIX [p026](https://www.roboticsproceedings.org/rss19/p026.html), and IJRR DOI [10.1177/02783649241273668](https://doi.org/10.1177/02783649241273668); π0 arXiv HTML [2410.24164v4](https://arxiv.org/html/2410.24164v4) and RSS XXI [p010](https://www.roboticsproceedings.org/rss21/p010.html); π0.5 arXiv HTML [2504.16054](https://arxiv.org/abs/2504.16054) and PMLR [v305/black25a](https://proceedings.mlr.press/v305/black25a.html).

## SmolVLA citation facts and architecture

### Takeaway
SmolVLA is an arXiv preprint, not a conference paper in any source checked here: Mustafa Shukor, Dana Aubakirova, Francesco Capuano, and coauthors, arXiv:2506.01844, submitted 2 June 2025 (v1 only on the abs page). The paper describes a frozen pretrained VLM plus a flow-matching action expert.

### Cited Findings
- Role: background. Title: “SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics.” Authors, in order: Mustafa Shukor, Dana Aubakirova, Francesco Capuano, Pepijn Kooijmans, Steven Palma, Adil Zouitine, Michel Aractingi, Caroline Pascal, Martino Russi, Andres Marafioti, Simon Alibert, Matthieu Cord, Thomas Wolf, Remi Cadene. The paper marks Shukor, Aubakirova, Capuano, and Cadene as the core team. Affiliation line on the paper: Hugging Face, Sorbonne University, valeo.ai (Cord), École Normale Supérieure Paris-Saclay. — [arXiv:2506.01844](https://arxiv.org/abs/2506.01844)
- The abs page header reads “arXiv:2506.01844. cs.LG, cs.RO. Submitted 2025-06-02” and lists only “v1: 2025-06-02.” No conference, RSS, CoRL, or journal venue appears on that header. — [arXiv:2506.01844](https://arxiv.org/abs/2506.01844)
- Architecture, paper’s own wording: “SmolVLA is a lightweight VLA composed of a compact pretrained VLM, and an action expert trained with flow matching.” The VLM is SmolVLM-2. “We train only the action expert module, keeping the VLM frozen.” — [arXiv:2506.01844](https://arxiv.org/pdf/2506.01844) (implementation details and §3)
- The main model “contains 450 million parameters, with approximately 100 million dedicated to the action expert.” — [arXiv:2506.01844](https://arxiv.org/pdf/2506.01844)

### Inferences
- Treat SmolVLA as a 2025 arXiv preprint until a publisher page states acceptance. Nothing read here states a conference version.

### Gaps
- Individual affiliation for every coauthor is not separated on the author line, so only the paper’s grouped affiliation line is recorded.

## Neighbor papers

### Takeaway
Four neighbors are standard and are cited by SmolVLA (OpenVLA, Octo, Diffusion Policy, π0). π0.5 is a real π0 follow-on (CoRL 2025) that SmolVLA does not cite. All five are background, not fewer-step or fewer-layer methods.

### Cited Findings

#### OpenVLA — background
- Title: “OpenVLA: An Open-Source Vision-Language-Action Model.” arXiv:2406.09246. HTML header of v3: “arXiv:2406.09246v3 [cs.RO] 05 Sep 2024.” — [arXiv HTML v3](https://arxiv.org/html/2406.09246v3)
- Publisher venue: Proceedings of the 8th Conference on Robot Learning, PMLR 270:2679–2713. The PMLR volume page says the conference was held in Munich on 6–9 November 2024 and that volume 270 was published 12 January 2025. The paper’s PMLR bibtex `year` field is 2025. — [PMLR v270/kim25c](https://proceedings.mlr.press/v270/kim25c.html); [PMLR v270](https://proceedings.mlr.press/v270/)
- PMLR author list: Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan P. Foster, Pannag R. Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, Chelsea Finn. — [PMLR v270/kim25c](https://proceedings.mlr.press/v270/kim25c.html)
- arXiv v3 and the GitHub citation also include Grace Lam (between Ethan Foster and Pannag Sanketi). The project page marks Moo Jin Kim, Karl Pertsch, and Siddharth Karamcheti with equal-contribution asterisks. — [arXiv HTML v3](https://arxiv.org/html/2406.09246v3); [openvla/openvla citation](https://github.com/openvla/openvla); [openvla.github.io](https://openvla.github.io/)
- One-sentence claim, from the abstract: OpenVLA is a 7B-parameter open-source VLA, built on Llama 2 plus a visual encoder that fuses DINOv2 and SigLIP, trained on 970k real-world robot demonstrations. — [arXiv HTML v3](https://arxiv.org/html/2406.09246v3)

#### Octo — background
- Title: “Octo: An Open-Source Generalist Robot Policy.” arXiv:2405.12213, as cited by SmolVLA and as the abs URL. — [SmolVLA references](https://arxiv.org/pdf/2506.01844); [arXiv:2405.12213](https://arxiv.org/abs/2405.12213)
- Publisher venue: Robotics: Science and Systems (RSS) 2024, Delft, Netherlands, July 2024. DOI 10.15607/RSS.2024.XX.090. — [RSS XX p090](https://www.roboticsproceedings.org/rss20/p090.html)
- RSS author list (no “Octo Model Team” byline): Dibya Ghosh, Homer Rich Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias Kreiman, Charles Xu, Jianlan Luo, You Liang Tan, Lawrence Yunliang Chen, Quan Vuong, Ted Xiao, Pannag R. Sanketi, Dorsa Sadigh, Chelsea Finn, Sergey Levine. — [RSS XX p090](https://www.roboticsproceedings.org/rss20/p090.html)
- The arXiv HTML author block leads with “Octo Model Team” and includes Ria Doshi, who is not on the RSS proceedings author list. SmolVLA cites “Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias Kreiman, Charles Xu, et al.” — [arXiv:2405.12213](https://arxiv.org/abs/2405.12213); [SmolVLA references](https://arxiv.org/pdf/2506.01844)
- One-sentence claim, from the RSS abstract: Octo is a transformer-based policy trained on 800k Open X-Embodiment trajectories that can be instructed with language or goal images and finetuned to new sensors and action spaces. — [RSS XX p090](https://www.roboticsproceedings.org/rss20/p090.html)

#### Diffusion Policy (Chi et al.) — background
- Title: “Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.” arXiv:2303.04137. — [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)
- Conference version: RSS 2023, Daegu, Republic of Korea, July 2023. DOI 10.15607/RSS.2023.XIX.026. RSS authors: Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin C. M. Burchfiel, Shuran Song. Russ Tedrake is not on this RSS author list. The RSS abstract says 12 tasks. — [RSS XIX p026](https://www.roboticsproceedings.org/rss19/p026.html)
- Journal version: The International Journal of Robotics Research, DOI 10.1177/02783649241273668. SAGE page: first published online 11 October 2024; issue published September 2025; the HTML title year is 2025. Authors: Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song, with Chi and Xu marked joint first authors. The IJRR abstract says 15 tasks. — [SAGE/IJRR](https://doi.org/10.1177/02783649241273668)
- One-sentence claim, from the IJRR abstract: Diffusion Policy represents a robot’s visuomotor policy as a conditional denoising diffusion process over actions. — [SAGE/IJRR](https://doi.org/10.1177/02783649241273668)

#### π0 — background
- Title: “π0: A Vision-Language-Action Flow Model for General Robot Control” (rendered pi-zero / $\pi_0$). arXiv:2410.24164; the HTML read was v4. SmolVLA’s bibliography dates this preprint 2024. — [arXiv HTML v4](https://arxiv.org/html/2410.24164v4); [SmolVLA references](https://arxiv.org/pdf/2506.01844)
- Publisher venue: Robotics: Science and Systems 2025, Los Angeles, CA, USA, June 2025. DOI 10.15607/RSS.2025.XXI.010. — [RSS XXI p010](https://www.roboticsproceedings.org/rss21/p010.html)
- RSS authors: Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Robert Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi, Laura Smith, James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, Ury Zhilinsky. Physical Intelligence. — [RSS XXI p010](https://www.roboticsproceedings.org/rss21/p010.html)
- The arXiv v4 HTML author concatenation that was parsed does not include Laura Smith, who is on the RSS list. SmolVLA’s reference truncates after Brian Ichter with “et al.” and does not list her either. — [arXiv HTML v4](https://arxiv.org/html/2410.24164v4); [SmolVLA references](https://arxiv.org/pdf/2506.01844)
- One-sentence claim, from the π0 caption: the model uses a pretrained VLM backbone plus a separate action expert that produces continuous actions via flow matching. — [arXiv HTML v4](https://arxiv.org/html/2410.24164v4)

#### π0.5 — background, π0-line neighbor, not cited by SmolVLA
- Title: “π0.5: a Vision-Language-Action Model with Open-World Generalization.” arXiv:2504.16054. — [arXiv:2504.16054](https://arxiv.org/abs/2504.16054)
- Publisher venue: Proceedings of the 9th Conference on Robot Learning, PMLR 305:17–40, year 2025. Bibtex month field: 27–30 Sep. — [PMLR v305/black25a](https://proceedings.mlr.press/v305/black25a.html)
- Lead authors: Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, and others through Ury Zhilinsky (full PMLR list is on the proceedings page; “Brian Ichter” is lowercased as “brian ichter” in that bibtex). Physical Intelligence. — [PMLR v305/black25a](https://proceedings.mlr.press/v305/black25a.html); [arXiv:2504.16054](https://arxiv.org/abs/2504.16054)
- One-sentence claim, from the abstract: π0.5 is “a new model based on π0” that co-trains on heterogeneous robot, semantic, and web data for open-world generalization. — [arXiv:2504.16054](https://arxiv.org/abs/2504.16054)

### Inferences
- For a slide, prefer the publisher venue when one exists, and keep the arXiv id: OpenVLA = CoRL 2024 / PMLR 2025; Octo = RSS 2024; Diffusion Policy = RSS 2023 and IJRR (online 2024, issue 2025); π0 = arXiv 2024 and RSS 2025; π0.5 = arXiv 2025 and CoRL 2025. SmolVLA itself stays “arXiv preprint, 2025.”

### Gaps
- Exact calendar day of first arXiv submission was not copied from an abs header for Octo, π0, π0.5, or Diffusion Policy. Identifiers and the versions above are what was read.
- IJRR volume and page numbers were not present in the SAGE text that was read, only the DOI, online-first date, and issue month.
- City of CoRL 2025 for π0.5 was not on the PMLR bibtex that was read.

## Which of these SmolVLA actually cites, and why

### Takeaway
SmolVLA’s own bibliography and prose cite OpenVLA, Octo, π0, and Diffusion Policy (Chi et al.). They do not cite π0.5. The citation reasons below are paraphrases of SmolVLA’s introduction, related work, and experiment sections, not a survey of efficiency tricks.

### Cited Findings
- Cited. OpenVLA (Kim et al., 2024). Related work: OpenVLA “released a 7B-parameter VLA trained on publicly available data to generate discrete action tokens.” The introduction adds that OpenVLA and RT-2-X show open VLAs are feasible but “remain large, resource-intensive, and dependent on costly robotic platforms.” SmolVLA’s reference entry says “In 8th Annual Conference on Robot Learning, 2024,” which matches the conference year, not the PMLR bibtex year of 2025. — [SmolVLA §1–2 and references](https://arxiv.org/pdf/2506.01844)
- Cited. Octo (Team et al., 2024). Related work: “Early efforts such as Octo (Team et al., 2024) and RT-1 … trained transformer-based models from scratch on large-scale robotic demonstration datasets.” SmolVLA’s reference calls it an arXiv preprint (arXiv:2405.12213, 2024), even though RSS 2024 exists. Octo is also a LIBERO baseline in Table 2. — [SmolVLA §2, Table 2, references](https://arxiv.org/pdf/2506.01844)
- Cited. π0 (Black et al., 2024). Related work: because discrete action tokens limit continuous control, “π0 (Black et al., 2024) and DexVLA … proposed using diffusion-based decoders for continuous action generation,” and Black et al. adapt a pretrained VLM with “a large diffusion component–termed action expert.” Later, SmolVLA samples the flow-matching time “in keeping with Black et al. (2024),” and the baseline section calls π0 “a VLA which leverages a VLM combined with Flow Matching for action chunk prediction” (3.3B, PaliGemma). SmolVLA’s reference is “arXiv preprint arXiv:2410.24164, 2024,” not RSS 2025. — [SmolVLA §2, §3.1, §4.4, references](https://arxiv.org/pdf/2506.01844)
- Cited, under two Chi entries, and also mis-keyed once. Bibliography: Chi et al. (2023) and Chi et al. (2024), both titled “Diffusion policy: Visuomotor policy learning via action diffusion,” both labeled “The International Journal of Robotics Research.” The 2023 entry includes page “02783649241273668” (the IJRR article id). In prose, Chi et al. (2024) is grouped with other robotic policies that still struggle to generalize, and Chi et al. (2023) is cited for action chunks. The flow-matching ablation says flow matching beats L1 regression “in keeping with Black et al. (2024); Chi et al. (2024).” Meta-World Table 2 lists “Diffusion Policy (Chi et al., 2023).” — [SmolVLA §1, §3.3, §4.7, Table 2, references](https://arxiv.org/pdf/2506.01844)
- Not cited. No reference, arXiv id 2504.16054, or “π0.5” / “pi0.5” appears in the SmolVLA bibliography or the related-work section that was read. π0.5’s own abstract is what ties it to the π0 line (“a new model based on π0”). — [SmolVLA references](https://arxiv.org/pdf/2506.01844); [arXiv:2504.16054](https://arxiv.org/abs/2504.16054)

### Inferences
- On a related-work slide, OpenVLA, Octo, π0, and Diffusion Policy can be described as papers SmolVLA cites. π0.5 can be described only as a later π0-family neighbor, with an explicit “not cited by SmolVLA.”
- SmolVLA’s related-work sentence calls π0’s decoder “diffusion-based,” while π0’s own paper and SmolVLA’s later baseline paragraph call the same method flow matching. Use π0’s wording (flow matching) for the π0 claim, and do not copy “diffusion-based” as if it were π0’s title claim.

### Gaps
- LIBERO Table 2 labels a row “Diffusion Policy (Khazatsky et al., 2024).” In SmolVLA’s bibliography, Khazatsky et al. (2024) is “DROID: A large-scale in-the-wild robot manipulation dataset,” arXiv:2403.12945, not Chi et al. The Meta-World Diffusion Policy row is correctly keyed to Chi et al. (2023). The LIBERO attribution was not corrected against the DROID paper; it is flagged as an internal citation error. — [SmolVLA Table 2 and references](https://arxiv.org/pdf/2506.01844)
- SmolVLA dates both Chi entries as IJRR and puts 2023 on the DOI that SAGE shows as online-first on 11 October 2024 (issue September 2025). The separate RSS 2023 paper is real. SmolVLA does not cite the RSS proceedings entry.

## Depths and flow-matching steps stated by SmolVLA

### Takeaway
Sourced numbers only: the VLM is frozen and SmolVLA uses the first 16 LLM layers inside it; inference flow matching is fixed at 10 steps; action-expert depth is not stated.

### Cited Findings
- VLM frozen: “We train only the action expert module, keeping the VLM frozen.” The ablation section repeats: “The VLM backbone is frozen, and only the action expert is trained from scratch.” — [SmolVLA §4.3 and §4.7](https://arxiv.org/pdf/2506.01844)
- VLM depth, used: “We use only the first 16 layers of the large language model (LLM) within the VLM.” Separately, the architecture section says features come from layer $N$ and “setting $N$ to half the total layers ($N=L/2$)” is the speed/quality tradeoff they adopt. The integer $L$ is not written. — [SmolVLA §3.1 and §4.3](https://arxiv.org/pdf/2506.01844)
- Action-expert depth: not stated. The paper states a smaller hidden size, “$0.75\times d$,” and “approximately 100 million” parameters in the expert, and it describes interleaved cross-attention and causal self-attention blocks. It does not give a layer count for the expert. — [SmolVLA §3.1 and §4.3](https://arxiv.org/pdf/2506.01844)
- Flow-matching / denoising steps: “During inference, the flow matching is fixed to 10 steps.” — [SmolVLA §4.3](https://arxiv.org/pdf/2506.01844)
- Not a denoising-step count: Table 13’s values 1, 10, 30, and 50 are “Number of executed actions before updating observations,” and $n=50$ is the action-chunk length. Those are control/chunk settings, not the flow-matching step count. — [SmolVLA §4.3 and Table 13](https://arxiv.org/pdf/2506.01844)

### Inferences
- “First 16 layers” and “$N=L/2$” are both in the paper. Inferring “the full LLM has 32 layers” is an inference, not a sentence the paper states. Do not print 32 as a sourced depth.

### Gaps
- Action-expert depth: not stated.
- Full VLM depth $L$ as an integer: not stated. Used depth that is stated: 16 LLM layers.
