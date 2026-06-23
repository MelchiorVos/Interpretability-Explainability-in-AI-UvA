# Phase 4 - cross-accent generalization (summary)

Accents: Arabic, Mandarin, Hindi, Korean, Spanish, Vietnamese

## G1 - WER by layer (layer-12, native baseline)
- native (CMU) layer-12 WER: 0.038
- Arabic: layer-12 WER 0.209 (gap +0.170), first-sig layer 1
- Mandarin: layer-12 WER 0.248 (gap +0.210), first-sig layer 1
- Hindi: layer-12 WER 0.155 (gap +0.117), first-sig layer 1
- Korean: layer-12 WER 0.159 (gap +0.120), first-sig layer 0
- Spanish: layer-12 WER 0.190 (gap +0.152), first-sig layer 0
- Vietnamese: layer-12 WER 0.317 (gap +0.279), first-sig layer 1

## G2 - phoneme-probe native->accent gap
- Arabic: gap L0 +0.093 -> L12 +0.130
- Mandarin: gap L0 +0.117 -> L12 +0.176
- Hindi: gap L0 +0.123 -> L12 +0.056
- Korean: gap L0 +0.069 -> L12 +0.047
- Spanish: gap L0 +0.133 -> L12 +0.157
- Vietnamese: gap L0 +0.101 -> L12 +0.136

## G3 - gold phone-error signatures
- Arabic: 2202 errors / 599 utts (3.68/utt); top subs r->r*(289), z->s(140), p->b(101), dh->z(63), dh->d(55)
- Mandarin: 3244 errors / 600 utts (5.41/utt); top subs z->s(386), dh->d(295), n->ng(152), ih1->iy1(140), l->w(122)
- Hindi: 2871 errors / 600 utts (4.79/utt); top subs dh->d(248), z->s(237), t->t*(147), r->r*(123), ey1->eh(96)
- Korean: 1959 errors / 600 utts (3.27/utt); top subs dh->d(357), z->s(296), ih1->iy1(76), eh1->ae1(60), ow1->ao(58)
- Spanish: 3415 errors / 600 utts (5.69/utt); top subs z->s(484), dh->d(330), ih1->iy1(290), n->ng(79), ae1->aa1(70)
- Vietnamese: 4919 errors / 600 utts (8.2/utt); top subs dh->d(388), z->s(158), l->w(121), er0->ah0(113), ih1->iy1(99)
