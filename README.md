<div align="center">

# Awesome LLM Visual Segmentation

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![ACL 2026](https://img.shields.io/badge/ACL-2026-4F46E5)](https://aclanthology.org/2026.acl-long.2155/)
[![Paper](https://img.shields.io/badge/Paper-PDF-DC2626)](https://aclanthology.org/2026.acl-long.2155.pdf)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-16A34A)](CONTRIBUTING.md)

Papers, code, datasets, benchmarks and metrics for segmenting images and videos with large language models.

The companion repository for the ACL 2026 survey<br>
**[From Words to Pixels: A Comprehensive Survey on Large Language Models in Visual Segmentation](https://aclanthology.org/2026.acl-long.2155/)**

[Yizhou Wang](https://wyzjack.github.io/), Mang Tik Chiu, Lingzhi Zhang, Xuan Shen, Sohrab Amirghodsi, Yun Fu

<img src="assets/taxonomy.svg" width="100%" alt="Taxonomy of LLM-based visual segmentation methods in five families">

</div>

## Contents

- [Methods](#methods): [reasoning](#reasoning-segmentation) · [grounding and RES](#pixel-grounding--referring-expression-segmentation) · [open-vocabulary](#open-vocabulary-segmentation) · [video](#video-segmentation-with-llms) · [architectures](#llm-enhanced-architectures--strategies)
- [How the LLM connects to the mask](#how-the-llm-connects-to-the-mask)
- [Benchmarks](#benchmarks): [ReasonSeg](#reasonseg) · [RefCOCO, RefCOCO+ and RefCOCOg](#refcoco-refcoco-and-refcocog)
- [Datasets](#datasets)
- [Metrics in Python](#metrics-in-python)
- [Open problems](#open-problems)
- [Background reading](#background-reading)
- [Citation](#citation)

**New to the area?** Start with [LISA](https://arxiv.org/abs/2308.00692), which defined reasoning segmentation. Then read [GLaMM](https://arxiv.org/abs/2311.03356) for pixel grounding, [VISA](https://arxiv.org/abs/2407.11325) for video, and [Seg-Zero](https://arxiv.org/abs/2503.06520) for reinforcement learning.

## Methods

BibTeX for every paper on this page is in [`references.bib`](references.bib).

<!-- BEGIN methods -->
### Reasoning Segmentation

The query is implicit ("what would keep me dry?"), so the model has to infer the target before it can segment it. *(Survey Section 5)*

| Method | Paper | Venue | Code&nbsp;(GitHub&nbsp;stars) | Key idea |
| :-- | :-- | :-- | :-- | :-- |
| **LISA** | [LISA: Reasoning Segmentation via Large Language Model](https://arxiv.org/abs/2308.00692) | CVPR 2024 | [![stars](https://img.shields.io/github/stars/dvlab-research/LISA?style=flat&logo=github&label=code)](https://github.com/dvlab-research/LISA) | Defines reasoning segmentation. Adds a `<SEG>` token to the LMM vocabulary and decodes its embedding into a mask; introduces ReasonSeg. |
| **LISA++** | [LISA++: An Improved Baseline for Reasoning Segmentation with Large Language Model](https://arxiv.org/abs/2312.17240) | arXiv 2023 | – | Adds instance segmentation and segmentation-in-dialogue to LISA through new instruction data, with the architecture unchanged. |
| **SESAME** | [See, Say, and Segment: Teaching LMMs to Overcome False Premises](https://arxiv.org/abs/2312.08366) | CVPR 2024 | [![stars](https://img.shields.io/github/stars/see-say-segment/sesame?style=flat&logo=github&label=code)](https://github.com/see-say-segment/sesame) | Teaches the model to say when the queried object is absent and correct the false premise before segmenting. |
| **CoReS** | [CoReS: Orchestrating the Dance of Reasoning and Segmentation](https://arxiv.org/abs/2404.05673) | ECCV 2024 | [![stars](https://img.shields.io/github/stars/baoxiaoyi/CoReS?style=flat&logo=github&label=code)](https://github.com/baoxiaoyi/CoReS) | A dual chain of reasoning and segmenting that narrows from a coarse location to the final object. |
| **READ** | [Reasoning to Attend: Try to Understand How &lt;SEG&gt; Token Works](https://arxiv.org/abs/2412.17741) | CVPR 2025 | [![stars](https://img.shields.io/github/stars/rui-qian/READ?style=flat&logo=github&label=code)](https://github.com/rui-qian/READ) | Shows that `<SEG>` mostly encodes image-text semantic similarity, then turns that similarity map into point prompts. |
| **POPEN** | [POPEN: Preference-Based Optimization and Ensemble for LVLM-Based Reasoning Segmentation](https://arxiv.org/abs/2504.00640) | CVPR 2025 | – | Preference-based optimization of the LMM, plus a preference-weighted ensemble at inference, to improve masks and cut hallucination. |
| **Seg-Zero** | [Seg-Zero: Reasoning-Chain Guided Segmentation via Cognitive Reinforcement](https://arxiv.org/abs/2503.06520) | arXiv 2025 | [![stars](https://img.shields.io/github/stars/dvlab-research/Seg-Zero?style=flat&logo=github&label=code)](https://github.com/dvlab-research/Seg-Zero) | Decouples a reasoning model from a frozen segmenter and trains with reinforcement learning only, without reasoning annotations. |
| **VisionReasoner** | [VisionReasoner: Unified Reasoning-Integrated Visual Perception via Reinforcement Learning](https://arxiv.org/abs/2505.12081) | ICLR 2026 | [![stars](https://img.shields.io/github/stars/dvlab-research/VisionReasoner?style=flat&logo=github&label=code)](https://github.com/dvlab-research/VisionReasoner) | One RL-trained model with shared rewards for detection, segmentation and counting. |

### Pixel Grounding & Referring Expression Segmentation

The text describes the target explicitly, and the challenge is tying each phrase to the right pixels. *(Survey Section 6)*

| Method | Paper | Venue | Code&nbsp;(GitHub&nbsp;stars) | Key idea |
| :-- | :-- | :-- | :-- | :-- |
| **GRES** | [GRES: Generalized Referring Expression Segmentation](https://arxiv.org/abs/2306.00968) | CVPR 2023 | [![stars](https://img.shields.io/github/stars/henghuiding/ReLA?style=flat&logo=github&label=code)](https://github.com/henghuiding/ReLA) | Generalizes RES to expressions with many targets or none; contributes gRefCOCO and the ReLA baseline. |
| **RISCLIP** | [Extending CLIP's Image-Text Alignment to Referring Image Segmentation](https://arxiv.org/abs/2306.08498) | NAACL 2024 | – | Extends CLIP's image-text alignment to referring image segmentation with light added modules. |
| **TAS** | [Text Augmented Spatial-aware Zero-shot Referring Image Segmentation](https://arxiv.org/abs/2310.18049) | Findings of EMNLP 2023 | [![stars](https://img.shields.io/github/stars/Suoych/TAS?style=flat&logo=github&label=code)](https://github.com/Suoych/TAS) | Training-free zero-shot RES: mask proposals, text-augmented matching scores and a spatial rectifier. |
| **JMCELN** | [Referring Image Segmentation via Joint Mask Contextual Embedding Learning and Progressive Alignment Network](https://aclanthology.org/2023.emnlp-main.481/) | EMNLP 2023 | [repo](https://github.com/toyottttttt/referring-segmentation) (no code yet) | Learnable contextual embeddings and a progressive alignment network that reduce error propagation across cascade stages. |
| **GLaMM** | [GLaMM: Pixel Grounding Large Multimodal Model](https://arxiv.org/abs/2311.03356) | CVPR 2024 | [![stars](https://img.shields.io/github/stars/mbzuai-oryx/groundingLMM?style=flat&logo=github&label=code)](https://github.com/mbzuai-oryx/groundingLMM) | Generates natural-language responses interleaved with the matching object masks. |
| **PixelLM** | [PixelLM: Pixel Reasoning with Large Multimodal Model](https://arxiv.org/abs/2312.02228) | CVPR 2024 | [![stars](https://img.shields.io/github/stars/MaverickRen/PixelLM?style=flat&logo=github&label=code)](https://github.com/MaverickRen/PixelLM) | A light pixel decoder and segmentation codebook that avoid a separate heavy segmenter; introduces the multi-target MUSE benchmark. |
| **GROUNDHOG** | [GROUNDHOG: Grounding Large Language Models to Holistic Segmentation](https://arxiv.org/abs/2402.16846) | CVPR 2024 | [project page](https://groundhog-mllm.github.io/) | Grounds phrases by retrieving and merging entity masks instead of generating them from a token; curates M3G2. |
| **PSALM** | [PSALM: Pixelwise SegmentAtion with Large Multi-Modal Model](https://arxiv.org/abs/2403.14598) | ECCV 2024 | [![stars](https://img.shields.io/github/stars/zamling/PSALM?style=flat&logo=github&label=code)](https://github.com/zamling/PSALM) | A mask decoder and flexible input schema that let one LMM handle many segmentation tasks. |

### Open-Vocabulary Segmentation

Segment categories never seen in training, usually by carrying CLIP-style image-text alignment down to pixels. *(Survey Section 7)*

| Method | Paper | Venue | Code&nbsp;(GitHub&nbsp;stars) | Key idea |
| :-- | :-- | :-- | :-- | :-- |
| **OVSeg** | [Open-Vocabulary Semantic Segmentation with Mask-adapted CLIP](https://arxiv.org/abs/2210.04150) | CVPR 2023 | [![stars](https://img.shields.io/github/stars/facebookresearch/ov-seg?style=flat&logo=github&label=code)](https://github.com/facebookresearch/ov-seg) | Finetunes CLIP on masked regions, with mask prompt tuning, to fix its weakness on masked images. |
| **SegPrompt** | [SegPrompt: Boosting Open-world Segmentation via Category-level Prompt Learning](https://arxiv.org/abs/2308.06531) | ICCV 2023 | [![stars](https://img.shields.io/github/stars/aim-uofa/SegPrompt?style=flat&logo=github&label=code)](https://github.com/aim-uofa/SegPrompt) | Uses category-level prompts during training to improve class-agnostic, open-world segmentation. |
| **RPN** | [Relationship Prompt Learning is Enough for Open-Vocabulary Semantic Segmentation](https://openreview.net/forum?id=PKcCHncbzg) | NeurIPS 2024 | [![stars](https://img.shields.io/github/stars/liblacklucy/RPN?style=flat&logo=github&label=code)](https://github.com/liblacklucy/RPN) | Relationship prompts make a VLM output segmentation directly, with about 3M trainable parameters. |
| **MFuser** | [Mamba as a Bridge: Where Vision Foundation Models Meet Vision Language Models for Domain-Generalized Semantic Segmentation](https://arxiv.org/abs/2504.03193) | CVPR 2025 | [![stars](https://img.shields.io/github/stars/devinxzhang/MFuser?style=flat&logo=github&label=code)](https://github.com/devinxzhang/MFuser) | Mamba-based fusion of vision foundation models and VLMs for domain-generalized segmentation. |
| **SemiDAViL** | [SemiDAViL: Semi-supervised Domain Adaptation with Vision-Language Guidance for Semantic Segmentation](https://arxiv.org/abs/2504.06389) | CVPR 2025 | [![stars](https://img.shields.io/github/stars/hritam-98/SemiDAViL?style=flat&logo=github&label=code)](https://github.com/hritam-98/SemiDAViL) | Language-guided semi-supervised domain adaptation for semantic segmentation. |

### Video Segmentation with LLMs

Language-guided masks that must also stay consistent over time. *(Survey Section 8)*

| Method | Paper | Venue | Code&nbsp;(GitHub&nbsp;stars) | Key idea |
| :-- | :-- | :-- | :-- | :-- |
| **VISA** | [VISA: Reasoning Video Object Segmentation via Large Language Models](https://arxiv.org/abs/2407.11325) | ECCV 2024 | [![stars](https://img.shields.io/github/stars/cilinyan/VISA?style=flat&logo=github&label=code)](https://github.com/cilinyan/VISA) | Extends reasoning segmentation to video and releases a benchmark of 35,074 instruction-mask sequence pairs. |
| **ViLLa** | [ViLLa: Video Reasoning Segmentation with Large Language Model](https://arxiv.org/abs/2407.14500) | ICCV 2025 | [repo](https://github.com/rkzheng99/ViLLa) (no code yet) | Context synthesis and hierarchical temporal synchronization for long, crowded or occluded videos; introduces VideoReasonSeg. |
| **VideoLISA** | [One Token to Seg Them All: Language Instructed Reasoning Segmentation in Videos](https://arxiv.org/abs/2409.19603) | NeurIPS 2024 | [![stars](https://img.shields.io/github/stars/showlab/VideoLISA?style=flat&logo=github&label=code)](https://github.com/showlab/VideoLISA) | A single `<TRK>` token segments and tracks an object across frames; introduces the ReasonVOS benchmark. |
| **VideoGLaMM** | [VideoGLaMM: A Large Multimodal Model for Pixel-Level Visual Grounding in Videos](https://arxiv.org/abs/2411.04923) | CVPR 2025 | [![stars](https://img.shields.io/github/stars/mbzuai-oryx/VideoGLaMM?style=flat&logo=github&label=code)](https://github.com/mbzuai-oryx/VideoGLaMM) | Dual spatial-temporal encoders and a spatio-temporal decoder for pixel grounding in video conversations. |
| **VRS-HQ** | [The Devil is in Temporal Token: High Quality Video Reasoning Segmentation](https://arxiv.org/abs/2501.08549) | CVPR 2025 | [![stars](https://img.shields.io/github/stars/SitongGong/VRS-HQ?style=flat&logo=github&label=code)](https://github.com/SitongGong/VRS-HQ) | Frame-level `<SEG>` and temporal-level `<TAK>` tokens, with token-driven keyframe selection and SAM 2 propagation. |
| **GLUS** | [GLUS: Global-Local Reasoning Unified into A Single Large Language Model for Video Segmentation](https://arxiv.org/abs/2504.07962) | CVPR 2025 | [![stars](https://img.shields.io/github/stars/GLUS-video/GLUS?style=flat&logo=github&label=code)](https://github.com/GLUS-video/GLUS) | Unifies global context frames and local query frames in one video segmentation LMM. |

### LLM-Enhanced Architectures & Strategies

New ways to connect language models and segmenters: unified models, few-shot learning and agents. *(Survey Section 9)*

| Method | Paper | Venue | Code&nbsp;(GitHub&nbsp;stars) | Key idea |
| :-- | :-- | :-- | :-- | :-- |
| **SAM** | [Segment Anything](https://arxiv.org/abs/2304.02643) | ICCV 2023 | [![stars](https://img.shields.io/github/stars/facebookresearch/segment-anything?style=flat&logo=github&label=code)](https://github.com/facebookresearch/segment-anything) | The promptable segmentation foundation model that many of the methods in this list build on. |
| **LLaFS** | [LLaFS: When Large Language Models Meet Few-Shot Segmentation](https://arxiv.org/abs/2311.16926) | CVPR 2024 | [repo](https://github.com/lanyunzhu99/LLaFS) (no code yet) | Few-shot segmentation in which the LLM writes the mask as polygon coordinates. |
| **LLM-Seg** | [LLM-Seg: Bridging Image Segmentation and Large Language Model Reasoning](https://arxiv.org/abs/2404.08767) | CVPR Workshops 2024 | [![stars](https://img.shields.io/github/stars/wangjunchi/LLMSeg?style=flat&logo=github&label=code)](https://github.com/wangjunchi/LLMSeg) | Keeps SAM frozen and lets the LLM select among its mask proposals; releases LLM-Seg40K. |
| **LaSagnA** | [LaSagnA: Language-based Segmentation Assistant for Complex Queries](https://arxiv.org/abs/2404.08506) | arXiv 2024 | [![stars](https://img.shields.io/github/stars/congvvc/LaSagnA?style=flat&logo=github&label=code)](https://github.com/congvvc/LaSagnA) | Handles complex queries that name several categories, including ones absent from the image. |
| **OMG-LLaVA** | [OMG-LLaVA: Bridging Image-level, Object-level, Pixel-level Reasoning and Understanding](https://arxiv.org/abs/2406.19389) | NeurIPS 2024 | [![stars](https://img.shields.io/github/stars/lxtGH/OMG-Seg?style=flat&logo=github&label=code)](https://github.com/lxtGH/OMG-Seg) | Image-, object- and pixel-level understanding with one encoder, one decoder and one LLM. |
| **SAM4MLLM** | [SAM4MLLM: Enhance Multi-Modal Large Language Model for Referring Expression Segmentation](https://arxiv.org/abs/2409.10542) | ECCV 2024 | [![stars](https://img.shields.io/github/stars/AI-Application-and-Integration-Lab/SAM4MLLM?style=flat&logo=github&label=code)](https://github.com/AI-Application-and-Integration-Lab/SAM4MLLM) | The LMM finds point prompts for SAM in plain text, with no special tokens or architecture changes. |
| **Vitron** | [Vitron: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing](https://arxiv.org/abs/2412.19806) | NeurIPS 2024 | [![stars](https://img.shields.io/github/stars/SkyworkAI/Vitron?style=flat&logo=github&label=code)](https://github.com/SkyworkAI/Vitron) | One pixel-level LLM for understanding, generating, segmenting and editing images and video. |
| **HyperSeg** | [HyperSeg: Towards Universal Visual Segmentation with Large Language Model](https://arxiv.org/abs/2411.17606) | CVPR 2025 | [![stars](https://img.shields.io/github/stars/congvvc/HyperSeg?style=flat&logo=github&label=code)](https://github.com/congvvc/HyperSeg) | Universal image and video segmentation. The CVPR version is titled "Hybrid Segmentation Assistant with Fine-grained Visual Perceiver". |
| **DSV-LFS** | [DSV-LFS: Unifying LLM-Driven Semantic Cues with Visual Features for Robust Few-Shot Segmentation](https://arxiv.org/abs/2503.04006) | CVPR 2025 | [![stars](https://img.shields.io/github/stars/aminpdik/DSV-LFS?style=flat&logo=github&label=code)](https://github.com/aminpdik/DSV-LFS) | Combines LLM-derived semantic prompts with dense visual matching for few-shot segmentation. |
| **SegAgent** | [SegAgent: Exploring Pixel Understanding Capabilities in MLLMs by Imitating Human Annotator Trajectories](https://arxiv.org/abs/2503.08625) | CVPR 2025 | [![stars](https://img.shields.io/github/stars/aim-uofa/SegAgent?style=flat&logo=github&label=code)](https://github.com/aim-uofa/SegAgent) | Treats segmentation as a multi-step decision process in which the LMM clicks like a human annotator. |
<!-- END methods -->

## How the LLM connects to the mask

Many of these methods follow the design introduced by LISA. The LMM emits a special token, and the hidden embedding of that token is projected into a mask decoder.

<div align="center">
<img src="assets/lisa_pipeline.png" width="620" alt="LISA pipeline: the LMM outputs a special token whose embedding is projected into the image decoder to produce a mask">
</div>

The survey groups the alternatives by the role the LLM plays:

| Integration pattern | Examples | Role of the LLM | Bridge to vision |
| :-- | :-- | :-- | :-- |
| `<SEG>` token and reasoning chain | LISA, READ, CoReS, Seg-Zero, VisionReasoner | Generates multi-step reasoning | Special token, or a predicted box and points, passed to a mask decoder |
| Dense cross-modal alignment | PixelLM, PSALM, GLaMM | Matches text to pixels densely | Pixel-level feature alignment |
| LLM as query processor | GROUNDHOG, SegAgent | Processes the query or instruction | Entity mask retrieval, or click actions |
| Unified multimodal architecture | OMG-LLaVA, HyperSeg | Reasons and segments in one model | Hierarchical multimodal fusion |
| Foundation model enhancement | SAM4MLLM | Extends what SAM can be asked | LLM-generated SAM prompts |
| Temporal extension | VISA | Coordinates reasoning over video | Temporally aware LLM processing |

Information flows between the two sides in four ways:

| Flow | Examples | Strength | Cost |
| :-- | :-- | :-- | :-- |
| **Sequential:** LLM features condition the vision model | LISA, READ, CoReS, VisionReasoner | Interpretable | Information bottleneck |
| **Parallel:** joint processing | GLaMM, PixelLM | Rich exchange | Complex training |
| **Hierarchical:** staged fusion across scales | HyperSeg, OMG-LLaVA | Multi-scale | High complexity |
| **Adaptive:** a controller routes by context | SegAgent, Seg-Zero | Fits the task | Sophisticated design |

## Benchmarks

Numbers in the two main tables come from each method's own paper. Backbones, model sizes and training data differ, so read the tables as a map of the field rather than a strict ranking. Bold marks the highest value in a column. The raw data is in [`data/`](data), with a source for every row of the two main tables.

### ReasonSeg

<!-- BEGIN reasonseg -->
| Method | Variant | val gIoU | val cIoU | test gIoU | test cIoU |
| :-- | :-- | --: | --: | --: | --: |
| LISA | 13B, LLaVA-1.5, fine-tuned | 65.0 | **72.9** | 61.3 | 62.2 |
| LISA++ | 7B, LLaVA-1.5, fine-tuned | 64.2 | 68.1 | 57.0 | 59.5 |
| CoReS | 13B, LLaVA-1.5, fine-tuned | **68.1** | – | **65.5** | – |
| READ | 13B, LLaVA-1.5, fine-tuned | – | – | 62.2 | **62.8** |
| READ | 7B, LLaVA-1.5, fine-tuned | 59.8 | 67.6 | 58.5 | 58.6 |
| VISA | 7B, Chat-UniVi | 52.7 | 57.8 | – | – |
| HyperSeg | 3B, Mipha | 59.2 | 56.7 | – | – |
| LLM-Seg | fine-tuned, 20 epochs | 55.4 | 45.6 | – | – |
| Seg-Zero | 7B, Qwen2.5-VL, zero-shot | 62.6 | 62.0 | 57.5 | 52.0 |
| VisionReasoner | 7B, Qwen2.5-VL | 66.3 | – | 63.6 | – |
<!-- END reasonseg -->

This is a corrected version of Table 5 in the paper. VISA and HyperSeg are listed under val, LLM-Seg uses the values from its own paper, and READ-7B has been added.

**Larger models help.** Averaged over LISA, READ and CoReS on the test set, moving from 7B to 13B raises gIoU from 55.5 to 63.0. Averaged over LISA and READ, it raises cIoU from 57.8 to 62.5.

### RefCOCO, RefCOCO+ and RefCOCOg

All values are cIoU, except where marked.

<!-- BEGIN res -->
| Method | Base model | RefCOCO val | testA | testB | RefCOCO+ val | testA | testB | RefCOCOg val | test |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| LISA | LLaVA (v1) | 74.9 | 79.1 | 72.3 | 65.1 | 70.8 | 58.1 | 67.9 | 70.6 |
| PixelLM | LLaVA | 73.0 | 76.5 | 68.2 | 66.3 | 71.7 | 58.3 | 69.3 | 70.5 |
| GROUNDHOG | LLaVA-1.5 | 78.5 | 79.9 | 75.7 | 70.5 | 75.0 | 64.9 | 74.1 | 74.6 |
| GLaMM | Vicuna | 79.5 | 83.2 | 76.9 | 72.6 | 78.7 | 64.6 | 74.2 | 74.9 |
| VISA | Chat-UniVi | 72.4 | 75.5 | 68.1 | 59.8 | 64.8 | 53.1 | 65.5 | 66.4 |
| CoReS | LLaVA | 76.0 | 78.6 | 72.5 | 65.1 | 70.0 | 58.6 | 69.0 | 70.7 |
| SAM4MLLM | LLaVA-1.6 | 79.8 | 82.7 | 74.7 | 74.6 | 80.0 | 67.2 | 75.5 | 76.4 |
| OMG-LLaVA | InternLM2 | 77.2 | 79.8 | 74.1 | 68.7 | 73.0 | 61.6 | 71.7 | 71.9 |
| PSALM | Phi-1.5 | 83.6 | 84.7 | 81.6 | 72.9 | 75.5 | 70.1 | 73.8 | 74.4 |
| READ | LLaVA-1.5 | 78.1 | 80.2 | 73.2 | 68.4 | 73.7 | 60.4 | 70.1 | 71.4 |
| SegAgent | Qwen-VL | 79.7 | 81.4 | 76.6 | 72.5 | 75.8 | 66.9 | 75.1 | 75.2 |
| HyperSeg | Mipha | **84.8** | **85.7** | **83.4** | **79.0** | **83.5** | **75.2** | **79.4** | **78.9** |
| Seg-Zero | Qwen2.5-VL | – | 80.3 | – | – | 76.2 | – | – | 72.6 |
| VisionReasoner&nbsp;† | Qwen2.5-VL | – | 78.9 | – | – | 74.9 | – | – | 71.3 |
| POPEN | LLaVA | 79.3 | 82.0 | 74.1 | 73.1 | 77.0 | 65.1 | 75.4 | 75.6 |
<!-- END res -->

† VisionReasoner reports gIoU, so its row is not directly comparable and is left out of the bolding. Seg-Zero is evaluated zero-shot.

<details>
<summary><b>Results before LLMs</b></summary>
<br>

<!-- BEGIN res-pre-llm -->
| Method | Backbone | RefCOCO val | testA | testB | RefCOCO+ val | testA | testB | RefCOCOg val | test |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| [MCN](https://arxiv.org/abs/2003.08813) ([code](https://github.com/luogen1996/MCN)) | DarkNet-53 | 62.4 | 64.2 | 59.7 | 50.6 | 55.0 | 44.7 | 49.2 | 49.4 |
| [VLT](https://arxiv.org/abs/2108.05565) ([code](https://github.com/henghuiding/Vision-Language-Transformer)) | Swin-B | 73.0 | 76.0 | 69.6 | 63.5 | 68.4 | 56.9 | 63.5 | **66.2** |
| [LAVT](https://arxiv.org/abs/2112.02244) ([code](https://github.com/yz93/LAVT-RIS)) | Swin-B + BERT | 72.7 | 75.8 | 68.8 | 62.1 | 68.4 | 55.1 | 61.2 | 62.1 |
| [CRIS](https://arxiv.org/abs/2111.15174) ([code](https://github.com/DerrickWang005/CRIS.pytorch)) | ResNet-101 | 70.5 | 73.2 | 66.1 | 62.3 | 68.1 | 53.7 | 59.9 | 60.4 |
| GRES (ReLA) | Swin-B + BERT | **73.8** | **76.5** | **70.2** | **66.0** | **71.0** | **57.7** | 65.0 | 66.0 |
| [X-Decoder](https://arxiv.org/abs/2212.11270) ([code](https://github.com/microsoft/X-Decoder)) | DaViT-L | – | – | – | – | – | – | 64.6 | – |
| [SEEM](https://arxiv.org/abs/2304.06718) ([code](https://github.com/UX-Decoder/Segment-Everything-Everywhere-All-At-Once)) | DaViT-L | – | – | – | – | – | – | **65.7** | – |
<!-- END res-pre-llm -->

These values are taken from Table 7 of the survey. The best LLM-based cIoU is higher than the best result here on every split. The gap is 9.2 points on RefCOCO testA and 17.5 points on RefCOCO+ testB.

</details>

## Datasets

<!-- BEGIN datasets -->
| Dataset | Task | Paper | What it contains |
| :-- | :-- | :-- | :-- |
| **[RefCOCO / RefCOCO+ / RefCOCOg](https://github.com/lichengunc/refer)** | Referring expressions | [ECCV 2016](https://arxiv.org/abs/1608.00272) | COCO images with expressions that each identify one object. RefCOCO+ disallows location words; RefCOCOg expressions are longer. |
| **[PhraseCut](https://github.com/ChenyunWu/PhraseCutDataset)** | Referring expressions | [CVPR 2020](https://arxiv.org/abs/2008.01187) | Free-form phrases with region masks, built on Visual Genome. |
| **[Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/index.html)** | Referring expressions | [IJCV 2017](https://arxiv.org/abs/1602.07332) | Dense objects, attributes and relationships; the source of PhraseCut. |
| **[ReasonSeg](https://github.com/dvlab-research/LISA)** | Reasoning | [CVPR 2024](https://arxiv.org/abs/2308.00692) | Implicit queries that need reasoning or world knowledge; released with LISA. |
| **[YouTube-VOS](https://youtube-vos.org/)** | Video | [arXiv 2018](https://arxiv.org/abs/1809.03327) | Large-scale video object segmentation. |
| **[Refer-YouTube-VOS](https://youtube-vos.org/dataset/rvos/)** | Video | [ECCV 2020](https://youtube-vos.org/dataset/rvos/) | Language expressions for YouTube-VOS: 3,978 videos and about 15k expressions. |
| **[ActivityNet](http://activity-net.org/)** | Video | [CVPR 2015](http://activity-net.org/) | Untrimmed human-activity videos, used as a source for derived benchmarks. |
| **[EPIC-KITCHENS](https://epic-kitchens.github.io/)** | Video | [TPAMI 2020](https://arxiv.org/abs/2005.00343) | Egocentric kitchen activity. |
| **[ViCaS](https://github.com/Ali2500/ViCaS)** | Video | [CVPR 2025](https://arxiv.org/abs/2412.09754) | Video captions with phrase-grounded masks, for holistic and pixel-level understanding. |
| **[PASCAL VOC](http://host.robots.ox.ac.uk/pascal/VOC/)** | General segmentation | [IJCV 2010](http://host.robots.ox.ac.uk/pascal/VOC/) | 20 object classes; a standard zero-shot and few-shot test bed. |
| **[MS COCO](https://cocodataset.org/)** | General segmentation | [ECCV 2014](https://arxiv.org/abs/1405.0312) | Instance masks for common objects in context. |
| **[ADE20K](https://groups.csail.mit.edu/vision/datasets/ADE20K/)** | General segmentation | [CVPR 2017](https://arxiv.org/abs/1608.05442) | Densely labelled scenes with a large vocabulary. |
| **[Cityscapes](https://www.cityscapes-dataset.com/)** | General segmentation | [CVPR 2016](https://arxiv.org/abs/1604.01685) | Urban street scenes with fine pixel labels. |
<!-- END datasets -->

## Metrics in Python

IoU measures mask quality, but it cannot tell whether a wrong mask came from bad reasoning or bad decoding. [`segmetrics`](segmetrics/__init__.py) implements the standard scores and the complementary indicators proposed in Appendix B of the survey. It only needs NumPy.

```bash
pip install git+https://github.com/wyzjack/Awesome-LLM-Visual-Segmentation
```

```python
import numpy as np
import segmetrics as sm

target = np.zeros((100, 100)); target[20:60, 20:60] = 1
pred = np.zeros((100, 100)); pred[20:60, 30:70] = 1
other = np.zeros((100, 100)); other[20:60, 80:95] = 1

sm.giou([pred], [target])                                      # 0.6
sm.ciou([pred], [target])                                      # 0.6
sm.answer_guided_iou([pred], [target], answer_correct=[True])  # split by answer correctness
sm.constraint_satisfaction_rate([(pred, "left_of", [other])])  # 1.0
```

| Function | What it measures |
| :-- | :-- |
| `giou` | Mean of the per-sample IoUs. Small and large objects count equally. |
| `ciou` | Total intersection over total union. Large objects dominate. |
| `answer_guided_iou` | gIoU split by whether the intermediate answer was right, which separates reasoning errors from decoding errors. |
| `step_consistency` | Share of reasoning statements that agree with measured mask attributes. |
| `constraint_satisfaction_rate` | Share of prompts whose constraint holds for the predicted mask: `left_of`, `right_of`, `largest` or `not_touching`. |

## Open problems

- **Compositional instructions.** Multi-step reasoning, spatial and temporal relations, negation and conditional logic remain difficult.
- **Training data.** Large datasets that pair high-quality masks with multi-step or conversational instructions are lacking.
- **Interpretability.** It is still hard to explain how a chain of reasoning leads to a particular mask.
- **Unified models.** Segmentation is moving into models that also answer questions, generate and edit.

Three failure patterns recur on ReasonSeg: small targets, irregular shapes and spatial reasoning.

<details>
<summary><b>See failure cases from LISA-13B and READ-13B</b></summary>
<br>
<div align="center">
<img src="assets/failure_cases.jpg" width="760" alt="Failure cases of LISA and READ on small, irregular and spatially complex targets, next to the ground truth">
</div>
</details>

## Background reading

<!-- BEGIN background -->
- **Segmentation foundations:** [FCN](https://arxiv.org/abs/1411.4038), [U-Net](https://arxiv.org/abs/1505.04597), [DeepLab](https://arxiv.org/abs/1606.00915), [Mask R-CNN](https://arxiv.org/abs/1703.06870), [Panoptic Segmentation](https://arxiv.org/abs/1801.00868)
- **Vision-language and language models:** [Transformer](https://arxiv.org/abs/1706.03762), [CLIP](https://arxiv.org/abs/2103.00020), [ALIGN](https://arxiv.org/abs/2102.05918), [BLIP](https://arxiv.org/abs/2201.12086), [LLaVA](https://arxiv.org/abs/2304.08485), [LLaVA-1.5](https://arxiv.org/abs/2310.03744), [LLaVA-NeXT](https://llava-vl.github.io/blog/2024-01-30-llava-next/), [Vicuna](https://lmsys.org/blog/2023-03-30-vicuna/), [Phi-1.5](https://arxiv.org/abs/2309.05463), [Qwen-VL](https://arxiv.org/abs/2308.12966), [Chat-UniVi](https://arxiv.org/abs/2311.08046), [InternLM2](https://arxiv.org/abs/2403.17297), [Mipha](https://arxiv.org/abs/2403.06199), [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)
- **Related surveys:** [LLM survey](https://arxiv.org/abs/2303.18223), [In-context learning survey](https://arxiv.org/abs/2301.00234), [Multimodal LLM survey](https://arxiv.org/abs/2306.13549), [VLMs for vision tasks survey](https://arxiv.org/abs/2304.00685)
<!-- END background -->

## Contributing

Is a paper missing, or a number wrong? Open an issue or a pull request. [`CONTRIBUTING.md`](CONTRIBUTING.md) shows how to add a paper with one YAML entry.

## Citation

If this repository or the survey helps your research, please cite:

```bibtex
@inproceedings{wang-etal-2026-words,
  title     = {From Words to Pixels: A Comprehensive Survey on Large Language Models in Visual Segmentation},
  author    = {Wang, Yizhou and Chiu, Mang Tik and Zhang, Lingzhi and Shen, Xuan and Amirghodsi, Sohrab and Fu, Yun},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2026},
  address   = {San Diego, California, United States},
  publisher = {Association for Computational Linguistics},
  pages     = {46447--46461},
  doi       = {10.18653/v1/2026.acl-long.2155},
  url       = {https://aclanthology.org/2026.acl-long.2155/}
}
```
