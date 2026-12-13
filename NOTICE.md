# Attribution and external resources

The TPM-MI backbone is an audited implementation of the method in:

Shizhou Huang, Bo Xu, Changqun Li, Jiabo Ye, and Xin Lin.
**MNER-MI: A Multi-image Dataset for Multimodal Named Entity Recognition in Social Media.**
LREC-COLING 2024, pages 11452-11462.
https://aclanthology.org/2024.lrec-main.1001/

Original code: https://github.com/JinFish/MNER-MI
Reference model-file blob: `b7e3de6187808bf95b3d54778efbb36440d3a98b`.

This implementation includes explicit batch axes, missing-image masks, word
alignment, and full-original-word evaluation. It is not a byte-for-byte copy of
the upstream implementation or a claim to reproduce the upstream published score.

Qwen2.5-VL, BERT, and ViT model weights, tokenizer files, image processors, and the
MNER-MI dataset are obtained separately from their original providers. Their
respective licences and conditions continue to apply. This repository does not
redistribute pretrained weights, benchmark posts, images, or feature caches.
