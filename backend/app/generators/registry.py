import json
import random
from typing import Any

from app.core.config import settings
from app.generators.antonyms import AntonymsGenerator
from app.generators.base import BaseTaskGenerator, TaskDraft
from app.generators.case_inflection import CaseInflectionGenerator
from app.generators.lexicon_tasks import (
    CompoundWordsGenerator,
    OddOneOutGenerator,
    SynonymsGenerator,
)
from app.generators.morphology import (
    ComparativeDegreeGenerator,
    OrdinalNumeralsGenerator,
    PossessiveAffixesGenerator,
    PossessiveCaseGenerator,
    VerbImperativeGenerator,
    VerbNegationGenerator,
)
from app.generators.phonetics_tasks import (
    TatarLettersGapGenerator,
    VowelHarmonyGapGenerator,
)
from app.generators.plural_affixes import PluralAffixesGenerator
from app.generators.reading_tasks import (
    TextComprehensionGenerator,
    TextTitleMainIdeaGenerator,
)
from app.generators.russian import (
    RuAntonymsGenerator,
    RuDictionaryWordsGenerator,
    RuNounCaseGenerator,
    RuNounGenderGenerator,
    RuNounNumberGenerator,
    RuOddOneOutGenerator,
    RuOrthogramCombinationsGenerator,
    RuPairedConsonantGenerator,
    RuPartsOfSpeechGenerator,
    RuPhoneticsGenerator,
    RuSoftHardSignGenerator,
    RuSynonymsGenerator,
    RuUnpronounceableConsonantGenerator,
    RuUnstressedVowelGenerator,
)
from app.generators.syntax_tasks import (
    FindErrorSentenceGenerator,
    SentenceMCClozeGenerator,
    TrueFalseGrammarGenerator,
    WordOrderGenerator,
)
from app.generators.translation import TranslationGenerator
from app.generators.word_formation import (
    AbstractNounGenerator,
    ConsonantVoicingGenerator,
    NounProfessionGenerator,
)


class GeneratorRegistry:
    def __init__(self) -> None:
        self._generators: dict[str, BaseTaskGenerator] = {
            # --- Tatar Language (tt, Grades 5-9) ---
            # 1. Basic & Existing
            "case_inflection": CaseInflectionGenerator(),
            "plural_affixes": PluralAffixesGenerator(),
            "antonyms": AntonymsGenerator(),
            "translation": TranslationGenerator(),
            # 2. Morphology
            "possessive_affixes": PossessiveAffixesGenerator(),
            "possessive_case": PossessiveCaseGenerator(),
            "verb_negation": VerbNegationGenerator(),
            "verb_imperative": VerbImperativeGenerator(),
            "comparative_degree": ComparativeDegreeGenerator(),
            "ordinal_numerals": OrdinalNumeralsGenerator(),
            # 3. Word Formation
            "noun_profession": NounProfessionGenerator(),
            "abstract_noun": AbstractNounGenerator(),
            "consonant_voicing": ConsonantVoicingGenerator(),
            # 4. Lexicon
            "synonyms": SynonymsGenerator(),
            "compound_words": CompoundWordsGenerator(),
            "odd_one_out": OddOneOutGenerator(),
            # 5. Phonetics & Orthography
            "vowel_harmony_gap": VowelHarmonyGapGenerator(),
            "tatar_letters_gap": TatarLettersGapGenerator(),
            # 6. Syntax & Sentence
            "sentence_mc_cloze": SentenceMCClozeGenerator(),
            "true_false_grammar": TrueFalseGrammarGenerator(),
            "find_error_sentence": FindErrorSentenceGenerator(),
            "word_order": WordOrderGenerator(),
            # 7. Reading
            "text_comprehension": TextComprehensionGenerator(),
            "text_title_main_idea": TextTitleMainIdeaGenerator(),
            # --- Russian Language (ru, Grades 1-4) ---
            # 1. Orthography
            "ru_orthogram_combinations": RuOrthogramCombinationsGenerator(),
            "ru_unstressed_vowel": RuUnstressedVowelGenerator(),
            "ru_paired_consonant": RuPairedConsonantGenerator(),
            "ru_unpronounceable_consonant": RuUnpronounceableConsonantGenerator(),
            "ru_soft_hard_sign": RuSoftHardSignGenerator(),
            "ru_dictionary_words": RuDictionaryWordsGenerator(),
            # 2. Morphology
            "ru_noun_gender": RuNounGenderGenerator(),
            "ru_noun_number": RuNounNumberGenerator(),
            "ru_parts_of_speech": RuPartsOfSpeechGenerator(),
            "ru_noun_case": RuNounCaseGenerator(),
            # 3. Lexicon
            "ru_antonyms": RuAntonymsGenerator(),
            "ru_synonyms": RuSynonymsGenerator(),
            # 4. Phonetics & Classification
            "ru_phonetics": RuPhoneticsGenerator(),
            "ru_odd_one_out": RuOddOneOutGenerator(),
        }

    def get_generator(self, task_type: str, language: str | None = None) -> BaseTaskGenerator:
        if task_type not in self._generators:
            raise ValueError(f"Unknown task type '{task_type}'. Available types: {list(self._generators.keys())}")
        gen = self._generators[task_type]
        if language is not None and gen.language != language:
            raise ValueError(f"Task type '{task_type}' belongs to language '{gen.language}', not '{language}'.")
        return gen

    def list_supported_types(self, language: str | None = None) -> list[dict[str, str]]:
        return [
            {
                "task_type": gen.task_type,
                "language": gen.language,
                "category": gen.category,
                "topic_tag": gen.default_topic_tag,
                "topic_name": gen.topic_name_tt,
                "topic_name_tt": gen.topic_name_tt,
            }
            for gen in self._generators.values()
            if language is None or gen.language == language
        ]

    def generate_single(
        self,
        task_type: str,
        seed: int | None = None,
        language: str | None = None,
        **kwargs: Any,
    ) -> TaskDraft:
        gen = self.get_generator(task_type, language=language)
        return gen.generate(seed=seed, **kwargs)

    def assemble_variants(
        self,
        assignment_id: str,
        title: str,
        grade_level: int,
        variants_count: int = 1,
        seed: int | None = None,
        task_types: list[str] | None = None,
        questions_per_variant: int = 8,
        shuffle: bool = True,
        language: str = "tt",
    ) -> dict[str, Any]:
        """
        Assembles a full modular test with offline bundle data for mobile grading.
        Enforces maximum questions limit (A4 physical constraint <= 8) and strict language isolation.
        """
        if questions_per_variant > settings.MAX_QUESTIONS_PER_PAGE:
            raise ValueError(
                f"Requested {questions_per_variant} questions per variant exceeds A4 physical page limit ({settings.MAX_QUESTIONS_PER_PAGE})."
            )

        if task_types is not None:
            for t_name in task_types:
                self.get_generator(t_name, language=language)
            types_to_use = list(task_types)
        else:
            types_to_use = [k for k, g in self._generators.items() if g.language == language]

        if not types_to_use:
            raise ValueError(f"No generators registered for language '{language}'.")

        base_seed = seed if seed is not None else random.randint(1, 10_000_000)

        variants_data: list[dict[str, Any]] = []

        for v_idx in range(1, variants_count + 1):
            var_seed = base_seed + (v_idx * 1337)
            rng = random.Random(var_seed)

            if len(types_to_use) >= questions_per_variant:
                if shuffle:
                    chosen_types = rng.sample(types_to_use, questions_per_variant)
                else:
                    offset = ((v_idx - 1) * questions_per_variant) % len(types_to_use)
                    chosen_types = [
                        types_to_use[(offset + i) % len(types_to_use)] for i in range(questions_per_variant)
                    ]
            else:
                chosen_types = [types_to_use[i % len(types_to_use)] for i in range(questions_per_variant)]
                if shuffle:
                    rng.shuffle(chosen_types)

            questions: list[dict[str, Any]] = []
            seen_keys = set()
            for q_idx, q_type in enumerate(chosen_types, start=1):
                marker_id = 10 + q_idx
                gen = self.get_generator(q_type, language=language)
                draft = None
                for _ in range(12):
                    q_seed = rng.randint(1, 10_000_000)
                    cand = gen.generate(seed=q_seed, grade_level=grade_level)
                    key = (cand.prompt_tt, cand.expected_answer)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        draft = cand
                        break
                    draft = cand
                assert draft is not None

                questions.append(
                    {
                        "question_number": q_idx,
                        "marker_id": marker_id,
                        "prompt": draft.prompt_tt,
                        "topic_tag": draft.topic_tag,
                        "topic_name_tt": draft.topic_name_tt,
                        "cell_count": draft.cell_count,
                        "expected_answer": draft.expected_answer,
                        "expected_cells": draft.expected_cells,
                    }
                )

            qr_payload = {
                "tid": assignment_id,
                "var": v_idx,
                "page": 1,
                "tot": 1,
                "n_q": questions_per_variant,
            }
            if language != "tt":
                qr_payload["lang"] = language
            qr_signature = json.dumps(qr_payload, separators=(",", ":"))

            variants_data.append(
                {
                    "variant_id": v_idx,
                    "qr_signature": qr_signature,
                    "template_geometry": {
                        "format": "A4",
                        "corner_aruco_dict": settings.ARUCO_DICT,
                        "corner_aruco_ids": settings.CORNER_ARUCO_IDS,
                        "cell_dimensions_mm": {
                            "width": settings.CELL_WIDTH_MM,
                            "height": settings.CELL_HEIGHT_MM,
                        },
                    },
                    "questions": questions,
                }
            )

        return {
            "assignment_id": assignment_id,
            "title": title,
            "language": language,
            "alphabet_mask": "russian_33" if language == "ru" else "tatar_39",
            "total_variants": variants_count,
            "variants": variants_data,
        }


registry = GeneratorRegistry()
