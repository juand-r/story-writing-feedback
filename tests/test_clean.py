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
