"""Parallel Bangla/English sample sentence pairs for the tokenizer audit.

These are hand-written SAMPLE sentences (labelled as such) with the
same meaning in both languages, so token counts are comparable.
They are a demo set, not a benchmark.
"""

SAMPLE_PAIRS: list[dict[str, str]] = [
    {
        "id": "sample-pair-01",
        "bn": "বাংলাদেশ একটি নদীমাতৃক দেশ এবং এর রাজধানী ঢাকা।",
        "en": "Bangladesh is a riverine country and its capital is Dhaka.",
        "sample": True,
    },
    {
        "id": "sample-pair-02",
        "bn": "আজ সকালে আমি বাজারে গিয়ে তাজা সবজি ও মাছ কিনেছি।",
        "en": "This morning I went to the market and bought fresh vegetables and fish.",
        "sample": True,
    },
    {
        "id": "sample-pair-03",
        "bn": "শিক্ষার্থীরা প্রতিদিন স্কুলে যায় এবং নতুন নতুন বিষয় শেখে।",
        "en": "Students go to school every day and learn new subjects.",
        "sample": True,
    },
    {
        "id": "sample-pair-04",
        "bn": "বর্ষাকালে গ্রামের রাস্তাঘাট পানিতে ডুবে যায় এবং যাতায়াত কঠিন হয়ে পড়ে।",
        "en": "During the monsoon, village roads go under water and travel becomes difficult.",
        "sample": True,
    },
    {
        "id": "sample-pair-05",
        "bn": "কৃত্রিম বুদ্ধিমত্তা এখন চিকিৎসা, শিক্ষা ও কৃষিতে গুরুত্বপূর্ণ ভূমিকা রাখছে।",
        "en": "Artificial intelligence now plays an important role in medicine, education and agriculture.",
        "sample": True,
    },
    {
        "id": "sample-pair-06",
        "bn": "আমার মা প্রতিদিন সন্ধ্যায় পরিবারের সবার জন্য গরম চা তৈরি করেন।",
        "en": "My mother makes hot tea for everyone in the family every evening.",
        "sample": True,
    },
    {
        "id": "sample-pair-07",
        "bn": "নদীর তীরে বসে সূর্যাস্ত দেখা আমার সবচেয়ে প্রিয় অভিজ্ঞতাগুলোর একটি।",
        "en": "Watching the sunset sitting by the river is one of my favourite experiences.",
        "sample": True,
    },
    {
        "id": "sample-pair-08",
        "bn": "সঠিক তথ্য ছাড়া কোনো সিদ্ধান্ত নেওয়া উচিত নয়, কারণ ভুল তথ্য ভুল পথে নিয়ে যায়।",
        "en": "No decision should be made without correct information, because wrong information leads down the wrong path.",
        "sample": True,
    },
    {
        "id": "sample-pair-09",
        "bn": "ঢাকার যানজট কমাতে মেট্রোরেল একটি কার্যকর সমাধান হিসেবে কাজ করছে।",
        "en": "The metro rail is working as an effective solution to reduce traffic congestion in Dhaka.",
        "sample": True,
    },
    {
        "id": "sample-pair-10",
        "bn": "বই পড়ার অভ্যাস মানুষের চিন্তাশক্তি ও ভাষাজ্ঞান দুটোই বাড়িয়ে তোলে।",
        "en": "The habit of reading books improves both a person's thinking ability and language knowledge.",
        "sample": True,
    },
]
