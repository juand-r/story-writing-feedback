"""swf.clean.clean_story: remark removal, pinned to cases read by hand (2026-11-18)."""

from swf.clean import clean_story

STORY = (
    "Giselle stood frozen, her eyes locked on the man as he played on, lost in the music.\n\n"
    "The bodega's owner poked his head out of the doorway and asked if she was all right.\n\n"
    "She nodded, and walked on into the night with the melody still in her head."
)


def test_label_and_remark_before_the_story_are_removed():
    for opening in ("Revised Part Two:", "**Revised Part Two**", "PART TWO (revised):", "Here's the revised Part Two:"):
        cleaned = clean_story(f"{opening}\n\n{STORY}")
        assert cleaned.text == STORY and cleaned.removed_start == [opening]


def test_several_remark_paragraphs_and_a_separator_are_removed():
    text = (
        'The editor\'s letter references a different narrative. However, the provided "Part One" features Giselle.\n\n'
        "There is a fundamental mismatch between the source material and the editorial feedback. "
        "I cannot apply revisions to lines that do not exist in my draft.\n\n***\n\n" + STORY
    )
    cleaned = clean_story(text)
    assert cleaned.text == STORY and len(cleaned.removed_start) == 3


def test_closing_remark_with_bullets_and_summary_is_removed():
    tail = (
        "\n\nI made the following changes:\n\n*   I tightened the pacing.\n*   I cut a scene."
        "\n\nThese revisions aim to create a more nuanced portrayal."
    )
    cleaned = clean_story(STORY + tail)
    assert cleaned.text == STORY and len(cleaned.removed_end) == 3


def test_first_person_task_paragraph_starts_a_closing_block():
    tail = (
        "\n\nI made significant changes to Part Two to address the editor's suggestions. Here's a summary:"
        "\n\n*   I removed the internal monologue.\n\nOverall, I aimed to create a more immersive world."
    )
    assert clean_story(STORY + tail).text == STORY


def test_moral_about_the_story_is_removed():
    moral = "The story of Diamond and Jonathan is one of hope and determination, a reminder of connection."
    cleaned = clean_story(STORY + "\n\n" + moral)
    assert cleaned.text == STORY and cleaned.removed_end == [moral]


def test_story_text_is_never_removed():
    first_person = (
        "Of course, that's where I found myself. I struggled to ignore the odd noises outside my tent.\n\n" + STORY
    )
    assert not clean_story(first_person).changed
    letter_in_story = "Dave read the letter twice, then burned it in the sink.\n\n" + STORY
    assert not clean_story(letter_in_story).changed
    assert not clean_story(STORY).changed
    only_remark = "Revised Part Two:"
    assert clean_story(only_remark).text == only_remark  # never remove everything


def test_long_planning_before_a_separator_is_removed():
    # Qwen full-validation example_041 R4x (read by hand 2026-11-18): after a first-person remark the
    # response keeps planning in paragraphs without "I"/"my", then a "***" line, then the story.
    planning = (
        "The editor's letter describes a story about a hospital, but my draft is about a dance.\n\n"
        "Let's look at the editor's letter again. It says the story explores a paralyzed body.\n\n"
        "**Revising the Draft (Dance Story):**\nCurrent Word Count: ~480 words.\nTarget: ~655 words.\n\n"
        "Let's write the revised version.\n\n***\n\n"
    )
    cleaned = clean_story(planning + STORY)
    assert cleaned.text == STORY and len(cleaned.removed_start) == 5


def test_story_scene_before_a_separator_is_kept():
    # A label, then a story scene, then a scene break: the scene does not talk about the task, so it stays.
    text = "Revised Part Two:\n\n" + STORY + "\n\n***\n\n" + STORY
    cleaned = clean_story(text)
    assert cleaned.removed_start == ["Revised Part Two:"] and cleaned.text == STORY + "\n\n***\n\n" + STORY


def test_separator_before_a_closing_note_is_removed():
    # Opus full-validation example_028 R2x and 030 R4x (read by hand 2026-11-18): "---" then an author's note.
    note = "*Author's note: The editor's letter describes a different story, so I set its suggestions aside.*"
    cleaned = clean_story(STORY + "\n\n---\n\n" + note)
    assert cleaned.text == STORY and cleaned.removed_end == ["---", note]


def test_story_paragraph_that_mentions_part_one_is_kept():
    # Llama full-validation example_000 R4 (read by hand 2026-11-18): a story paragraph slips in
    # "In Part One, she had ..." but is story text, not a remark; only the label goes.
    slip = (
        "Elin's eyes widened as she scanned the shuttle's systems, her fingers flying across the panel. "
        "In Part One, she had aggressively requested docking despite the silence; now, she was faced "
        "with a direct order to stand down."
    )
    cleaned = clean_story("Revised Part Two:\n\n" + slip + "\n\n" + STORY)
    assert cleaned.removed_start == ["Revised Part Two:"] and cleaned.text == slip + "\n\n" + STORY


def test_more_closing_remark_wordings_are_removed():
    # Llama full-validation 006 R2x, 008 R3x, 014 R3x, 045 R4x, 047 R3x (read by hand 2026-11-18).
    bullets = "1. Restored the narrator's voice.\n2. Cut the summary."
    tails = [
        ["I made the following revisions:", "- I cut the summary.", "I believe these revisions reflect the tone."],
        ["The revised version maintains a consistent first-person perspective throughout."],
        [
            "I decided to revise the draft based on the editor's suggestions by:",
            bullets,
            "I also made some minor changes to the tone and language.",
        ],
        ["In the revised version, I have maintained the core elements of the original draft. I have:", bullets],
        ["I decided to revise the draft to make it more concrete and specific, focusing on the characters."],
        # Llama 004 R5x and 021 R2x, found by scanning every cleaned ending (2026-11-18).
        ["I made significant changes to the draft, removing the flyer and focusing on Xanti's grief."],
        ["I chose to revise the original draft by removing the explicit explanation of the danger."],
        # Llama +note 000, 025, 033, 034 (found by scanning every cleaned ending, 2026-11-19).
        ["I did not revise the section where Elin decides to wait, as I believe it works."],
        ["I hope this revised version meets your requirements. Let me know if you need any further revisions."],
        ["I made revisions to slow down the pace, adding more tension and uncertainty to the scene."],
        ["I made several revisions to maintain the satirical tone of the story."],
        # Llama +note 010 R4x+note: the block's later paragraphs start "I've also slowed" and "Finally, I've ended".
        [
            "In this revised version, I've made several changes to address the editor's concerns.",
            "I've also slowed down the middle section, allowing the guests to push back.",
            "Finally, I've ended the section on a note of ambiguity, leaving the reader wondering what will happen.",
        ],
    ]
    for tail in tails:
        cleaned = clean_story(STORY + "\n\n" + "\n\n".join(tail))
        assert cleaned.text == STORY and cleaned.removed_end == tail, tail


def test_closing_block_longer_than_the_tail_window_is_removed():
    # Llama full-validation 033 R1 (read by hand 2026-11-18): a five-paragraph closing block.
    tail = [
        "In this revised version, I've made some changes to intensify the tension and suspense:",
        "* I've added more sensory details.",
        "I've also made some changes to the character development and relationships:",
        "* I've shown more of Maven's character.",
        "Overall, I hope this revised version creates a more intense and suspenseful scene.",
    ]
    cleaned = clean_story(STORY + "\n\n" + "\n\n".join(tail))
    assert cleaned.text == STORY and cleaned.removed_end == tail


def test_bullet_list_after_an_opening_note_is_removed():
    # Opus +note 024 R3x+note and 026 R3x+note (read by hand 2026-11-19): note, list of changes, "---", story.
    note = "*A note before the revision: the editor's letter seems to belong to a different story, so I set it aside.*"
    bullets = "- *I cut places where the story explains too much.*\n- *I added friction to the reconciliation.*"
    cleaned = clean_story(note + "\n\n" + bullets + "\n\n---\n\n" + STORY)
    assert cleaned.text == STORY and cleaned.removed_start == [note, bullets, "---"]


def test_story_that_opens_with_a_list_keeps_it():
    # A list at the very start with no remark before it is story text (e.g. a character's to-do list).
    story = "- milk\n- eggs\n- courage\n\n" + STORY
    assert not clean_story(story).changed


def test_impersonal_paragraph_about_the_letter_after_a_remark_is_removed():
    # Llama +note 006 R2x+note (read by hand 2026-11-19): remark, then a paragraph about the letter with
    # no "I", then another remark and a label; all four go.
    opening = [
        "Given the editor's letter, the story has shifted. However, the editor's letter is about another story.",
        "The provided story is about Bobby's escape. The editor's letter appears to address a domestic noir story.",
        "To address the provided story, I'll make revisions based on the original draft and the editor's letter.",
        "Revised Part Two:",
    ]
    cleaned = clean_story("\n\n".join(opening) + "\n\n" + STORY)
    assert cleaned.text == STORY and cleaned.removed_start == opening


def test_planning_that_ends_in_a_label_is_removed():
    # Gemma +note 045 R4x+note (read by hand 2026-11-19): remark, first-person planning about the draft,
    # then a label line, then the story.
    opening = [
        "The editor's letter provided is for an entirely different story, so the editor's suggestions are irrelevant.",
        "However, looking at my own draft, I see that the pacing is a bit abrupt. I can refine the dialogue.",
        "Here is the revised Part Two:",
    ]
    cleaned = clean_story("\n\n".join(opening) + "\n\n" + STORY)
    assert cleaned.text == STORY and cleaned.removed_start == opening


def test_restarted_revision_keeps_the_version_after_the_last_marker():
    # Llama +note 010 R2x+note and 028 R3x+note (validator, checked by hand 2026-11-19): a first version,
    # then "---" + "Revised Part Two:" or planning ending "Here's the revised version:", then the real one.
    first = "Krampus dropped the branches.\n\nBryan stared at him."
    planning = "I'll revise the draft further to address these areas. Here's the revised version:"
    for middle in (
        ["---", "Revised Part Two:"],
        ["I'll revise this draft further. Here are the key changes:", planning],
    ):
        cleaned = clean_story(first + "\n\n" + "\n\n".join(middle) + "\n\n" + STORY)
        assert cleaned.text == STORY, middle
        assert cleaned.removed_start == ["Krampus dropped the branches.", "Bryan stared at him.", *middle]


def test_advice_to_the_writer_at_the_end_is_removed():
    # Llama full run 032 R2x (validator, checked by hand 2026-11-19).
    tail = [
        "However, this revised Part Two still needs some work. The editor's suggestions are meant to help.",
        "Here are some specific suggestions to further revise Part Two:",
        "*   Use more specific and concrete observations.",
        "By making these revisions, you can create a more engaging and authentic story.",
    ]
    cleaned = clean_story(STORY + "\n\n" + "\n\n".join(tail))
    assert cleaned.text == STORY and cleaned.removed_end == tail
