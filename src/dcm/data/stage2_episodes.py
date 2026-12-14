"""Stage 2 multi-chunk, all-chunks-queried, and sequential update episode generators."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import re
from typing import Any, Optional, Sequence

from dcm.data.dense_probes import (
    OnlineSquadDenseSampler,
    build_invented_eval_episodes,
    build_unique_squad_episodes,
    sample_open_vocab_copy_episode,
)
from dcm.data.multi_chunk import CITY_POOLS, PROJECT_POOLS, EpisodeQA, MultiChunkEpisode
from dcm.data.natural_episodes import (
    EXTRACTIVE_SYSTEM_PROMPTS,
    SPLIT_TECH_POOLS,
    SquadMultiChunkSource,
    normalize_squad_answer,
    window_paragraph_around_span,
)
from dcm.data.synthetic import SHARED_ROLES, SPLIT_POOLS


@dataclass
class Stage2Episode:
    """Rich multi-chunk episode carrying positive, negative, mid-horizon, and update metadata."""

    episode: MultiChunkEpisode
    neg_qas: list[EpisodeQA] = field(default_factory=list)
    mid_qas: list[EpisodeQA] = field(default_factory=list)
    update_spec: Optional[dict[str, Any]] = None
    family: str = "squad_all"


def _window_squad_para(
    title: str,
    context: str,
    qas: Sequence[dict[str, Any]],
    anchor_qa: dict[str, Any],
    max_words: int,
    with_prefix: bool = True,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Window a SQuAD paragraph around anchor_qa and return (chunk_text, body_text, in_win_qas)."""
    char_spans = [
        (anchor_qa["answer_start"], anchor_qa["answer_start"] + len(anchor_qa["answer"]))
    ]
    prefix = f"{title}: " if (with_prefix and title) else ""
    chunk_text = window_paragraph_around_span(
        context,
        target_char_spans=char_spans,
        max_words=max_words,
        prefix=prefix,
    )
    body = (
        chunk_text.split(": ", 1)[1]
        if (with_prefix and title and ": " in chunk_text)
        else chunk_text
    )
    norm_chunk = normalize_squad_answer(chunk_text)
    in_win: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for qa in qas:
        q_str = str(qa["question"]).strip()
        a_str = str(qa["answer"]).strip()
        if not q_str or q_str in seen_q:
            continue
        norm_a = normalize_squad_answer(a_str)
        if norm_a and norm_a in norm_chunk:
            seen_q.add(q_str)
            in_win.append(qa)
    if not in_win:
        in_win = [anchor_qa]
    return chunk_text, body, in_win


def _sample_distinct_squad_paras(
    squad_src: SquadMultiChunkSource,
    num_paras: int,
    rng: random.Random,
    exclude_titles: Optional[set[str]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sample distinct-article SQuAD paragraphs + unrelated sibling/other QAs for L_neg."""
    excl = exclude_titles or set()
    cand_idxs = [
        i
        for i in range(len(squad_src.articles))
        if squad_src.articles[i]["title"] not in excl
    ]
    if len(cand_idxs) < num_paras:
        cand_idxs = list(range(len(squad_src.articles)))
    chosen_art_idxs = rng.sample(cand_idxs, k=num_paras)

    chosen: list[dict[str, Any]] = []
    neg_pool: list[dict[str, Any]] = []
    for art_idx in chosen_art_idxs:
        art = squad_src.articles[art_idx]
        title = art["title"]
        p_idx = rng.randrange(len(art["paras"]))
        para = art["paras"][p_idx]
        chosen.append({"title": title, "context": para["context"], "qas": para["qas"]})
        for j, sib in enumerate(art["paras"]):
            if j == p_idx:
                continue
            for qa in sib["qas"]:
                neg_pool.append(qa)

    if len(neg_pool) < 4:
        used_titles = {c["title"] for c in chosen}
        extra_idxs = [
            i for i in range(len(squad_src.articles)) if squad_src.articles[i]["title"] not in used_titles
        ]
        for art_idx in rng.sample(extra_idxs, k=min(4, len(extra_idxs))):
            art = squad_src.articles[art_idx]
            para = rng.choice(art["paras"])
            for qa in para["qas"]:
                neg_pool.append(qa)

    return chosen, neg_pool


def _make_neg_episode_qas(
    neg_pool: Sequence[dict[str, Any]],
    rng: random.Random,
    sys_qa: str,
    count: int = 2,
    num_chunks: int = 1,
) -> list[EpisodeQA]:
    if not neg_pool:
        return []
    picked = rng.sample(list(neg_pool), k=min(count, len(neg_pool)))
    return [
        EpisodeQA(
            question=q["question"],
            answer=q["answer"],
            task_type="neg",
            source_chunk=0,
            eval_chunk=num_chunks,
            system_prompt=sys_qa,
            use_qa_header=True,
        )
        for q in picked
    ]


class Stage2EpisodeSampler:
    """Curriculum-aware Stage 2 episode generator for N=1, 2, 4, 8 + updates."""

    def __init__(
        self,
        squad_src: SquadMultiChunkSource,
        split: str = "train",
        seed: int = 42,
        max_chunk_words: int = 160,
        probes_per_para: int = 6,
        stage2b_curriculum: bool = False,
    ) -> None:
        if split not in SPLIT_POOLS:
            raise ValueError(f"Unknown split: {split!r}")
        self.squad_src = squad_src
        self.split = split
        self.seed = seed
        self.max_chunk_words = max_chunk_words
        self.stage2b_curriculum = bool(stage2b_curriculum)
        self.rng = random.Random(seed)
        self.dense_n1 = OnlineSquadDenseSampler(
            squad_train=squad_src,
            max_chunk_words=max_chunk_words,
            cf_swap_prob=0.50,
            probes_per_para=probes_per_para,
            seed=seed + 101,
        )

    def sample_curriculum_num_chunks(self, step: int) -> int:
        r = self.rng.random()
        if self.stage2b_curriculum:
            # Astra Section 4.3 warm-started N8 curriculum
            if step <= 400:
                if r < 0.15:
                    return 1
                if r < 0.55:
                    return 2
                if r < 0.85:
                    return 4
                return 8
            if step <= 1200:
                if r < 0.15:
                    return 1
                if r < 0.40:
                    return 2
                if r < 0.70:
                    return 4
                return 8
            if r < 0.10:
                return 1
            if r < 0.30:
                return 2
            if r < 0.60:
                return 4
            return 8
        if step <= 400:
            return 1 if r < 0.40 else 2
        if step <= 1400:
            if r < 0.20:
                return 1
            if r < 0.65:
                return 2
            return 4
        if step <= 2600:
            if r < 0.15:
                return 1
            if r < 0.40:
                return 2
            if r < 0.85:
                return 4
            return 8
        if r < 0.15:
            return 1
        if r < 0.30:
            return 2
        if r < 0.70:
            return 4
        return 8

    def sample_episode(self, num_chunks: int) -> Stage2Episode:
        if num_chunks <= 1:
            return self.sample_n1()
        r = self.rng.random()
        if self.stage2b_curriculum:
            # Astra Section 4.3: 45% SQuAD all, 30% update/noop, 10% distractor, 10% open_vocab, 5% synth
            if r < 0.45:
                return self.sample_squad_all_chunks(num_chunks=num_chunks)
            if r < 0.75:
                return self.sample_sequential_update(num_chunks=num_chunks)
            if r < 0.85:
                return self.sample_distractor_recall(num_chunks=num_chunks)
            if r < 0.95:
                return self.sample_open_vocab_multi(num_chunks=num_chunks)
            return self.sample_synthetic_multi(num_chunks=num_chunks)
        if r < 0.40:
            return self.sample_squad_all_chunks(num_chunks=num_chunks)
        if r < 0.65:
            return self.sample_sequential_update(num_chunks=num_chunks)
        if r < 0.80:
            return self.sample_distractor_recall(num_chunks=num_chunks)
        if r < 0.90:
            return self.sample_open_vocab_multi(num_chunks=num_chunks)
        return self.sample_synthetic_multi(num_chunks=num_chunks)

    def sample_n1(self) -> Stage2Episode:
        for _ in range(16):
            ep, _, sib_neg = self.dense_n1.sample_episode_with_neg()
            if ep is not None:
                if sib_neg is not None:
                    neg_list = [sib_neg]
                else:
                    _, neg_pool = _sample_distinct_squad_paras(
                        self.squad_src, 1, self.rng
                    )
                    neg_list = _make_neg_episode_qas(
                        neg_pool,
                        self.rng,
                        EXTRACTIVE_SYSTEM_PROMPTS[0],
                        count=1,
                        num_chunks=1,
                    )
                return Stage2Episode(episode=ep, neg_qas=neg_list, family="squad_n1")
        raise RuntimeError("Failed to sample N=1 dense episode after retries.")

    def sample_squad_all_chunks(
        self,
        num_chunks: int = 4,
        cf_prob: float = 0.35,
    ) -> Stage2Episode:
        """Sample N distinct SQuAD paragraphs and query EVERY chunk 0..N-1."""
        sys_qa = self.rng.choice(EXTRACTIVE_SYSTEM_PROMPTS)
        paras, neg_pool = _sample_distinct_squad_paras(self.squad_src, num_chunks, self.rng)

        chunks: list[str] = []
        qas: list[EpisodeQA] = []
        mid_qas: list[EpisodeQA] = []

        for c_idx, p in enumerate(paras):
            title = p["title"]
            qa_picked = self.rng.choice(p["qas"])
            chunk_text, body, in_win = _window_squad_para(
                title=title,
                context=p["context"],
                qas=p["qas"],
                anchor_qa=qa_picked,
                max_words=self.max_chunk_words,
                with_prefix=True,
            )

            ans_str = qa_picked["answer"]
            old_ans: Optional[str] = None
            task_type = f"squad_c{c_idx}"
            if self.rng.random() < cf_prob and len(ans_str) >= 2:
                pat_str = (
                    (r"(?<!\w)" if ans_str[0].isalnum() else "")
                    + re.escape(ans_str)
                    + (r"(?!\w)" if ans_str[-1].isalnum() else "")
                )
                if re.search(pat_str, body, flags=re.IGNORECASE):
                    repl = self.dense_n1._pick_cf_replacement(
                        title, ans_str, normalize_squad_answer(chunk_text)
                    )
                    if repl is not None:
                        new_body, n_sub = re.subn(
                            pat_str, lambda _: repl, body, flags=re.IGNORECASE
                        )
                        new_chunk = f"{title}: {new_body}" if title else new_body
                        if n_sub >= 1 and normalize_squad_answer(ans_str) not in normalize_squad_answer(new_chunk):
                            chunk_text = new_chunk
                            old_ans = ans_str
                            ans_str = repl
                            task_type = "squad_cf"

            chunks.append(chunk_text)
            q_obj = EpisodeQA(
                question=qa_picked["question"],
                answer=ans_str,
                task_type=task_type,
                source_chunk=c_idx,
                eval_chunk=num_chunks,
                old_answer=old_ans,
                alt_answers=qa_picked["answers"] if old_ans is None else (ans_str,),
                system_prompt=sys_qa,
                use_qa_header=True,
            )
            qas.append(q_obj)
            if num_chunks >= 8 and c_idx < 4:
                mid_qas.append(
                    EpisodeQA(
                        question=q_obj.question,
                        answer=q_obj.answer,
                        task_type=q_obj.task_type,
                        source_chunk=c_idx,
                        eval_chunk=4,
                        old_answer=q_obj.old_answer,
                        alt_answers=q_obj.alt_answers,
                        system_prompt=sys_qa,
                        use_qa_header=True,
                    )
                )

            if num_chunks <= 2 and len(in_win) > 1:
                second = next((q for q in in_win if q["question"] != qa_picked["question"]), None)
                if second is not None and (old_ans is None or normalize_squad_answer(second["answer"]) in normalize_squad_answer(chunk_text)):
                    qas.append(
                        EpisodeQA(
                            question=second["question"],
                            answer=second["answer"],
                            task_type=f"squad_c{c_idx}",
                            source_chunk=c_idx,
                            eval_chunk=num_chunks,
                            alt_answers=second["answers"],
                            system_prompt=sys_qa,
                            use_qa_header=True,
                        )
                    )

        neg_qas = _make_neg_episode_qas(neg_pool, self.rng, sys_qa, count=2, num_chunks=num_chunks)
        ep = MultiChunkEpisode(
            chunks=chunks,
            intermediate_qas=[],
            final_qas=qas,
            source="squad_all",
        )
        return Stage2Episode(episode=ep, neg_qas=neg_qas, mid_qas=mid_qas, family="squad_all")

    def sample_sequential_update(
        self,
        num_chunks: int = 4,
        allow_repeat_confirm: bool = True,
    ) -> Stage2Episode:
        """Sample C_old -> ... -> C_new -> ... episode with updated + unchanged entity/other facts."""
        sys_qa = self.rng.choice(EXTRACTIVE_SYSTEM_PROMPTS)
        firsts = SPLIT_POOLS[self.split]["first_names"]
        lasts = SPLIT_POOLS[self.split]["last_names"]
        picked_f = self.rng.sample(firsts, k=min(4, len(firsts)))
        picked_l = self.rng.sample(lasts, k=min(4, len(lasts)))
        names = [f"{fn} {ln}" for fn, ln in zip(picked_f, picked_l)]
        ent_a, ent_b, ent_c = names[0], names[1], names[2]

        cities = self.rng.sample(CITY_POOLS[self.split], k=min(4, len(CITY_POOLS[self.split])))
        dbs = self.rng.sample(SPLIT_TECH_POOLS[self.split]["databases"], k=min(4, len(SPLIT_TECH_POOLS[self.split]["databases"])))
        langs = self.rng.sample(SPLIT_TECH_POOLS[self.split]["languages"], k=min(4, len(SPLIT_TECH_POOLS[self.split]["languages"])))
        projects = self.rng.sample(PROJECT_POOLS[self.split], k=min(3, len(PROJECT_POOLS[self.split])))
        roles = SHARED_ROLES
        role_a, role_b = self.rng.sample(roles, k=2)

        a_city_old, a_city_new = cities[0], cities[1]
        a_db_old, a_db_new = dbs[0], dbs[1]
        b_city, b_db, b_lang = cities[2], dbs[2], langs[0]
        a_proj = projects[0]

        update_city = self.rng.random() < 0.5
        phrasing_kind = "legacy"
        is_noop = False

        if self.stage2b_curriculum:
            # Astra Section 4.3: 30% clean_overwrite, 20% explicit_correction, 35% reversed_order, 15% noop
            pr = self.rng.random()
            if pr < 0.30:
                phrasing_kind = "clean_overwrite"
            elif pr < 0.50:
                phrasing_kind = "explicit_correction"
            elif pr < 0.85:
                phrasing_kind = "reversed_order"
            else:
                phrasing_kind = "noop"
                is_noop = True

        if update_city:
            old_span = a_city_old
            new_span = a_city_new
            unchanged_a_val = a_db_old
            upd_q = f"Which city does {ent_a} currently work in?"
            same_q = f"Which database system does {ent_a} maintain?"
            old_sent_a = f"Staff registry: {ent_a} works as {role_a} in {a_city_old} and maintains the {a_db_old} cluster for {a_proj}."
            if phrasing_kind == "clean_overwrite":
                upd_sent = self.rng.choice((
                    f"Relocation update: {ent_a} currently works in {a_city_new}.",
                    f"Office update: {ent_a} is now based in {a_city_new} leading {a_proj}.",
                ))
            elif phrasing_kind == "explicit_correction":
                upd_sent = self.rng.choice((
                    f"Relocation update: {ent_a} has moved from {a_city_old} to {a_city_new} to continue leading {a_proj}.",
                    f"Transfer notice: {ent_a} relocated offices from {a_city_old} to {a_city_new}.",
                ))
            elif phrasing_kind == "reversed_order":
                upd_sent = self.rng.choice((
                    f"Roster revision: {ent_a} is now stationed in {a_city_new} instead of {a_city_old}.",
                    f"Directory correction: {ent_a} works in {a_city_new}, not {a_city_old}.",
                ))
            elif phrasing_kind == "noop":
                upd_sent = self.rng.choice((
                    f"Verification note: {ent_a} still works in {a_city_old}.",
                    f"Roster check: {ent_a} remains stationed in {a_city_old} for {a_proj}.",
                ))
            else:
                new_phrasings = (
                    f"Relocation update: {ent_a} has moved from {a_city_old} to {a_city_new} to continue leading {a_proj}.",
                    f"Roster revision: {ent_a} is now stationed in {a_city_new} instead of {a_city_old}.",
                    f"Transfer notice: {ent_a} relocated offices from {a_city_old} to {a_city_new}.",
                )
                upd_sent = self.rng.choice(new_phrasings)
        else:
            old_span = a_db_old
            new_span = a_db_new
            unchanged_a_val = a_city_old
            upd_q = f"Which database system does {ent_a} currently maintain?"
            same_q = f"Which city does {ent_a} work in?"
            old_sent_a = f"Staff registry: {ent_a} works as {role_a} in {a_city_old} and maintains the {a_db_old} cluster for {a_proj}."
            if phrasing_kind == "clean_overwrite":
                upd_sent = self.rng.choice((
                    f"Infrastructure update: {ent_a} currently maintains the {a_db_new} database.",
                    f"System notice: {ent_a}'s primary database is now {a_db_new}.",
                ))
            elif phrasing_kind == "explicit_correction":
                upd_sent = self.rng.choice((
                    f"Infrastructure update: {ent_a} migrated from {a_db_old} to {a_db_new} as the primary database.",
                    f"Revision log: {ent_a}'s active database cluster switched from {a_db_old} to {a_db_new}.",
                ))
            elif phrasing_kind == "reversed_order":
                upd_sent = self.rng.choice((
                    f"System change: {ent_a} now maintains {a_db_new} instead of {a_db_old} for {a_proj}.",
                    f"Database correction: {ent_a} runs {a_db_new}, not {a_db_old}.",
                ))
            elif phrasing_kind == "noop":
                upd_sent = self.rng.choice((
                    f"Verification note: {ent_a} still maintains the {a_db_old} database.",
                    f"Infrastructure check: {ent_a} continues maintaining {a_db_old} for {a_proj}.",
                ))
            else:
                new_phrasings = (
                    f"Infrastructure update: {ent_a} migrated from {a_db_old} to {a_db_new} as the primary database.",
                    f"System change: {ent_a} now maintains {a_db_new} instead of {a_db_old} for {a_proj}.",
                    f"Revision log: {ent_a}'s active database cluster switched from {a_db_old} to {a_db_new}.",
                )
                upd_sent = self.rng.choice(new_phrasings)

        old_sent_b = f"Partner profile: {ent_b} serves as {role_b} in {b_city}, programming mainly in {b_lang}."
        other_q = f"Which city does {ent_b} work in?"
        other_ans = b_city

        if num_chunks <= 2:
            old_idx, new_idx = 0, 1
        elif self.stage2b_curriculum:
            # Allow 0, 1, or more post-update distractors across N=4 and N=8
            old_idx = self.rng.randint(0, max(0, num_chunks - 2))
            new_idx = self.rng.randint(old_idx + 1, num_chunks - 1)
        elif num_chunks <= 4:
            old_idx = self.rng.randint(0, max(0, num_chunks - 3))
            new_idx = self.rng.randint(old_idx + 1, max(old_idx + 1, num_chunks - 2))
        else:
            old_idx = self.rng.randint(0, 2)
            new_idx = self.rng.randint(old_idx + 1, num_chunks - 3)

        # Stage 2B distractor tail mix: 25% both clean, 15% old+sq, 20% new+sq, 40% both+sq
        if self.stage2b_curriculum:
            dr = self.rng.random()
            if dr < 0.25:
                old_has_sq, new_has_sq = False, False
            elif dr < 0.40:
                old_has_sq, new_has_sq = True, False
            elif dr < 0.60:
                old_has_sq, new_has_sq = False, True
            else:
                old_has_sq, new_has_sq = True, True
        else:
            old_has_sq, new_has_sq = True, True

        def _embed_sent(core_sent: str, sq_body: str, include_sq: bool) -> str:
            if not include_sq or not sq_body:
                return core_sent
            if not self.stage2b_curriculum:
                return f"{core_sent} {sq_body}"
            pos_r = self.rng.random()
            if pos_r < 0.50:
                return f"{core_sent} {sq_body}"
            if pos_r < 0.75:
                return f"{sq_body} {core_sent}"
            # Middle insertion at sentence boundary if possible
            mid_dot = sq_body.find(". ", len(sq_body) // 3)
            if mid_dot != -1:
                return f"{sq_body[: mid_dot + 1]} {core_sent} {sq_body[mid_dot + 2 :]}"
            return f"{core_sent} {sq_body}"

        distractors, neg_pool = _sample_distinct_squad_paras(self.squad_src, num_chunks, self.rng)
        chunks: list[str] = []
        for i in range(num_chunks):
            d = distractors[i]
            tail_words = self.rng.randint(30, 120) if self.stage2b_curriculum else 90
            d_text, d_body, _ = _window_squad_para(
                title=d["title"],
                context=d["context"],
                qas=d["qas"],
                anchor_qa=d["qas"][0],
                max_words=tail_words,
                with_prefix=True,
            )
            if i == old_idx:
                chunks.append(_embed_sent(f"{old_sent_a} {old_sent_b}", d_body, old_has_sq))
            elif i == new_idx:
                repeat_part = ""
                if (not is_noop) and allow_repeat_confirm and self.rng.random() < 0.15:
                    repeat_part = f" Verification note: {ent_b} remains based in {b_city} using {b_lang}."
                chunks.append(_embed_sent(f"{upd_sent}{repeat_part}", d_body, new_has_sq))
            else:
                chunks.append(d_text)

        target_ans = old_span if is_noop else new_span
        updated_qa = EpisodeQA(
            question=upd_q,
            answer=target_ans,
            task_type="update_noop" if is_noop else "update_new",
            source_chunk=new_idx,
            eval_chunk=num_chunks,
            old_answer=None if is_noop else old_span,
            system_prompt=sys_qa,
            use_qa_header=True,
        )
        same_qa = EpisodeQA(
            question=same_q,
            answer=unchanged_a_val,
            task_type="update_same_entity_unchanged",
            source_chunk=old_idx,
            eval_chunk=num_chunks,
            system_prompt=sys_qa,
            use_qa_header=True,
        )
        other_qa = EpisodeQA(
            question=other_q,
            answer=other_ans,
            task_type="update_other_entity_unchanged",
            source_chunk=old_idx,
            eval_chunk=num_chunks,
            system_prompt=sys_qa,
            use_qa_header=True,
        )

        # Pre-update baseline QAs evaluated right after old_idx for exact Collateral measurement
        pre_same_qa = EpisodeQA(
            question=same_q,
            answer=unchanged_a_val,
            task_type="update_same_entity_unchanged",
            source_chunk=old_idx,
            eval_chunk=old_idx + 1,
            system_prompt=sys_qa,
            use_qa_header=True,
        )
        pre_other_qa = EpisodeQA(
            question=other_q,
            answer=other_ans,
            task_type="update_other_entity_unchanged",
            source_chunk=old_idx,
            eval_chunk=old_idx + 1,
            system_prompt=sys_qa,
            use_qa_header=True,
        )

        neg_qas = [
            EpisodeQA(
                question=f"Which city does {ent_c} work in?",
                answer=cities[3 % len(cities)],
                task_type="neg",
                source_chunk=0,
                eval_chunk=num_chunks,
                system_prompt=sys_qa,
                use_qa_header=True,
            ),
            EpisodeQA(
                question=f"Which database system does {ent_b} maintain?",
                answer=b_db,
                task_type="neg",
                source_chunk=0,
                eval_chunk=num_chunks,
                system_prompt=sys_qa,
                use_qa_header=True,
            ),
        ]
        neg_qas.extend(_make_neg_episode_qas(neg_pool, self.rng, sys_qa, count=1, num_chunks=num_chunks))

        mid_qas: list[EpisodeQA] = []
        if num_chunks >= 8 and old_idx < 4:
            if new_idx < 4:
                mid_qas.append(EpisodeQA(question=upd_q, answer=new_span, task_type="update_new", source_chunk=new_idx, eval_chunk=4, old_answer=old_span, system_prompt=sys_qa, use_qa_header=True))
            mid_qas.append(EpisodeQA(question=same_q, answer=unchanged_a_val, task_type="update_same_entity_unchanged", source_chunk=old_idx, eval_chunk=4, system_prompt=sys_qa, use_qa_header=True))
            mid_qas.append(EpisodeQA(question=other_q, answer=other_ans, task_type="update_other_entity_unchanged", source_chunk=old_idx, eval_chunk=4, system_prompt=sys_qa, use_qa_header=True))

        update_spec = {
            "old_chunk_idx": old_idx,
            "new_chunk_idx": new_idx,
            "is_noop": is_noop,
            "phrasing": phrasing_kind,
            "updated_entity": ent_a,
            "updated_old_span": old_span,
            "updated_new_span": target_ans,
            "same_entity_unchanged_spans": [unchanged_a_val],
            "other_entity_spans": [ent_b, b_city, b_lang],
            "unchanged_spans": [ent_b, b_city, b_lang, unchanged_a_val],
            "updated_qa": updated_qa,
            "same_entity_unchanged_qa": same_qa,
            "other_entity_unchanged_qa": other_qa,
            "pre_update_unchanged_qas": [pre_same_qa, pre_other_qa],
        }
        ep = MultiChunkEpisode(
            chunks=chunks,
            intermediate_qas=[],
            final_qas=[updated_qa, same_qa, other_qa],
            source="update",
        )
        return Stage2Episode(
            episode=ep,
            neg_qas=neg_qas,
            mid_qas=mid_qas,
            update_spec=update_spec,
            family="update",
        )

    def sample_distractor_recall(self, num_chunks: int = 4) -> Stage2Episode:
        """Place 1-2 factual paragraphs among N-k unrelated distractor chunks."""
        sys_qa = self.rng.choice(EXTRACTIVE_SYSTEM_PROMPTS)
        num_fact = 1 if num_chunks <= 2 else (2 if self.rng.random() < 0.4 else 1)
        paras, neg_pool = _sample_distinct_squad_paras(self.squad_src, num_chunks, self.rng)

        if self.rng.random() < 0.7:
            fact_idxs = [0] + (sorted(self.rng.sample(range(1, num_chunks), k=num_fact - 1)) if num_fact > 1 else [])
        else:
            fact_idxs = sorted(self.rng.sample(range(num_chunks), k=num_fact))
        fact_set = set(fact_idxs)

        chunks: list[str] = []
        qas: list[EpisodeQA] = []
        mid_qas: list[EpisodeQA] = []
        for idx, p in enumerate(paras):
            qa_picked = self.rng.choice(p["qas"])
            chunk_text, _body, in_win = _window_squad_para(
                title=p["title"],
                context=p["context"],
                qas=p["qas"],
                anchor_qa=qa_picked,
                max_words=self.max_chunk_words,
                with_prefix=True,
            )
            chunks.append(chunk_text)
            if idx in fact_set:
                for q in in_win[:2]:
                    qa_obj = EpisodeQA(
                        question=q["question"],
                        answer=q["answer"],
                        task_type="distractor_recall",
                        source_chunk=idx,
                        eval_chunk=num_chunks,
                        alt_answers=q["answers"],
                        system_prompt=sys_qa,
                        use_qa_header=True,
                    )
                    qas.append(qa_obj)
                    if num_chunks >= 8 and idx < 4:
                        mid_qas.append(
                            EpisodeQA(
                                question=q["question"],
                                answer=q["answer"],
                                task_type="distractor_recall",
                                source_chunk=idx,
                                eval_chunk=4,
                                alt_answers=q["answers"],
                                system_prompt=sys_qa,
                                use_qa_header=True,
                            )
                        )
            else:
                for q in p["qas"][:1]:
                    neg_pool.append(q)

        neg_qas = _make_neg_episode_qas(neg_pool, self.rng, sys_qa, count=2, num_chunks=num_chunks)
        ep = MultiChunkEpisode(chunks=chunks, intermediate_qas=[], final_qas=qas, source="distractor")
        return Stage2Episode(episode=ep, neg_qas=neg_qas, mid_qas=mid_qas, family="distractor")

    def sample_open_vocab_multi(self, num_chunks: int = 4) -> Stage2Episode:
        sys_qa = self.rng.choice(EXTRACTIVE_SYSTEM_PROMPTS)
        chunks: list[str] = []
        qas: list[EpisodeQA] = []
        mid_qas: list[EpisodeQA] = []
        for idx in range(num_chunks):
            sub = sample_open_vocab_copy_episode(
                rng=self.rng,
                text_cands=self.dense_n1.text_cands,
                digit_cands=self.dense_n1.digit_cands,
                probes_per_para=4,
                facts_per_chunk=2,
                distractor_count=1,
                split=self.split,
            )
            chunks.append(sub.chunks[0])
            q_pick = self.rng.choice(sub.final_qas)
            qa_obj = EpisodeQA(
                question=q_pick.question,
                answer=q_pick.answer,
                task_type="open_vocab_multi",
                source_chunk=idx,
                eval_chunk=num_chunks,
                system_prompt=q_pick.system_prompt or sys_qa,
                use_qa_header=True,
            )
            qas.append(qa_obj)
            if num_chunks >= 8 and idx < 4:
                mid_qas.append(
                    EpisodeQA(
                        question=qa_obj.question,
                        answer=qa_obj.answer,
                        task_type="open_vocab_multi",
                        source_chunk=idx,
                        eval_chunk=4,
                        system_prompt=qa_obj.system_prompt,
                        use_qa_header=True,
                    )
                )
        extra_sub = sample_open_vocab_copy_episode(
            rng=self.rng,
            text_cands=self.dense_n1.text_cands,
            digit_cands=self.dense_n1.digit_cands,
            probes_per_para=2,
            facts_per_chunk=2,
            distractor_count=1,
            split=self.split,
        )
        neg_qas = [
            EpisodeQA(
                question=q.question,
                answer=q.answer,
                task_type="neg",
                source_chunk=0,
                eval_chunk=num_chunks,
                system_prompt=q.system_prompt or sys_qa,
                use_qa_header=True,
            )
            for q in extra_sub.final_qas[:2]
        ]
        ep = MultiChunkEpisode(chunks=chunks, intermediate_qas=[], final_qas=qas, source="open_vocab")
        return Stage2Episode(episode=ep, neg_qas=neg_qas, mid_qas=mid_qas, family="open_vocab")

    def sample_synthetic_multi(self, num_chunks: int = 4) -> Stage2Episode:
        sys_qa = self.rng.choice(EXTRACTIVE_SYSTEM_PROMPTS)
        firsts = SPLIT_POOLS[self.split]["first_names"]
        lasts = SPLIT_POOLS[self.split]["last_names"]
        k_ppl = min(num_chunks + 2, len(firsts), len(lasts))
        f_pick = self.rng.sample(firsts, k=k_ppl)
        l_pick = self.rng.sample(lasts, k=k_ppl)
        names = [f"{fn} {ln}" for fn, ln in zip(f_pick, l_pick)]
        cities = self.rng.sample(CITY_POOLS[self.split], k=min(num_chunks + 2, len(CITY_POOLS[self.split])))
        roles = SHARED_ROLES

        chunks: list[str] = []
        qas: list[EpisodeQA] = []
        mid_qas: list[EpisodeQA] = []
        for idx in range(num_chunks):
            name = names[idx]
            city = cities[idx % len(cities)]
            role = self.rng.choice(roles)
            pin = f"{self.rng.randint(1000, 9999)}"
            code = f"{chr(self.rng.randint(65, 90))}{chr(self.rng.randint(65, 90))}-{self.rng.randint(100, 999)}"
            chunks.append(
                f"Personnel record: {name} works as {role} in {city}, uses access code {code}, and holds security PIN {pin}."
            )
            kind = self.rng.choice(("pin", "code", "city"))
            if kind == "pin":
                q, a = f"What is {name}'s security PIN? Reply with only the exact value.", pin
            elif kind == "code":
                q, a = f"What is {name}'s access code? Reply with only the exact value.", code
            else:
                q, a = f"Which city does {name} work in? Reply with only the city name.", city
            qa_obj = EpisodeQA(
                question=q,
                answer=a,
                task_type="synth_multi",
                source_chunk=idx,
                eval_chunk=num_chunks,
                system_prompt=sys_qa,
                use_qa_header=True,
            )
            qas.append(qa_obj)
            if num_chunks >= 8 and idx < 4:
                mid_qas.append(
                    EpisodeQA(
                        question=q,
                        answer=a,
                        task_type="synth_multi",
                        source_chunk=idx,
                        eval_chunk=4,
                        system_prompt=sys_qa,
                        use_qa_header=True,
                    )
                )

        unseen_name = names[-1]
        neg_qas = [
            EpisodeQA(
                question=f"What is {unseen_name}'s security PIN?",
                answer="0000",
                task_type="neg",
                source_chunk=0,
                eval_chunk=num_chunks,
                system_prompt=sys_qa,
                use_qa_header=True,
            )
        ]
        ep = MultiChunkEpisode(chunks=chunks, intermediate_qas=[], final_qas=qas, source="synthetic")
        return Stage2Episode(episode=ep, neg_qas=neg_qas, mid_qas=mid_qas, family="synthetic")


def build_stage2_val_suites(
    squad_val: SquadMultiChunkSource,
    seed: int = 42,
) -> dict[str, Any]:
    """Build deterministic Stage 2 evaluation suites matching Stage 1C val + N=2/4/8 + Update."""
    val_n1 = build_unique_squad_episodes(
        squad_val, num_paragraphs=32, max_qas_per_para=4, seed=seed, offset=20_000
    )
    sampler = Stage2EpisodeSampler(squad_val, split="val", seed=seed + 55_000)

    def _build_all_chunks_suite(n_chunks: int, count: int) -> list[Stage2Episode]:
        out: list[Stage2Episode] = []
        for _ in range(count):
            out.append(sampler.sample_squad_all_chunks(num_chunks=n_chunks, cf_prob=0.0))
        return out

    val_n2 = _build_all_chunks_suite(2, 24)
    val_n4 = _build_all_chunks_suite(4, 20)
    val_n8 = _build_all_chunks_suite(8, 12)

    val_update_n2 = [
        sampler.sample_sequential_update(num_chunks=2, allow_repeat_confirm=False)
        for _ in range(24)
    ]
    val_update_n4 = [
        sampler.sample_sequential_update(num_chunks=4, allow_repeat_confirm=False)
        for _ in range(16)
    ]
    val_invented = build_invented_eval_episodes()

    return {
        "val_n1": val_n1,
        "val_n2": val_n2,
        "val_n4": val_n4,
        "val_n8": val_n8,
        "val_update_n2": val_update_n2,
        "val_update_n4": val_update_n4,
        "val_invented": val_invented,
    }
