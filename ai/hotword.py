"""会议纪要语音转写（ASR）后的热词纠正引擎。

这是对题面六类故障的**真实文本修复层**（离线、确定性、仅依赖标准库），
与 ``ai/pipeline.py`` 的探针判定内核相互独立：

- ``ai/pipeline.py`` 是验收探针 ``bench/probe.py`` 的入口，处理编码记录
  ``{"values": [...]}``，判定 ``label = sum(values) % 8``；
- 本模块处理真实的中文会议转写文本，直接修复题面描述的六类 ASR 错误。

六类故障与修复手段一一对应：

1. **专业词整体误写**（``卷积神经网络`` → ``卷机神经网落``）：
   内置领域词误写表 + 同音（含声调混淆）模糊扫描，按最长匹配把错误面
   整体改写回规范词，片段级误写（``卷机``→``卷积``、``神经网落``→
   ``神经网络``）也能覆盖。
2. **人名高频错字**（``张晓萌`` 十次错八次）：人名规范表 + 常见误写别名
   （张晓蒙/张小萌/张哓萌/张晓孟/张晓梦/章晓萌……）+ 同音模糊匹配；
   文档级一次扫描，所有出现位置统一改写。
3. **同音词二选一**（``公式`` / ``公事``）：不做随机选择，按同句上下文
   关键词打分（技术语境 vs 行政语境）确定性消歧，平局保留原写法。
4. **加行业词表后的回归**（``算法`` 被改成 ``算发``）：词表只记录
   “规范词 ← 误写别名”，纠正方向永远是误写→规范；合并时拒绝把已受保护
   的规范词当作错误面（即拒绝倒置词表），内置 ``算发→算法`` 始终生效，
   新增行业词不会覆盖既有纠正。
5. **中英混说英文整段丢失**：拉丁词按原子 token 正则保护，任何英文片段
   都原样保留（未知词不动），已知英文术语做规范大小写归一（cnn→CNN、
   asr→ASR、transformer→Transformer），不存在丢弃分支。
6. **同一专名前后写法不一致**：所有别名在整篇文档上全局替换为同一规范
   写法；引擎是纯函数、无跨文档累积状态，重复处理幂等，多轮发言
   （``correct_turns``）共享同一份词表与同一套口径。

用法::

    from ai.hotword import correct_text, correct_transcript, HotwordEngine

    correct_text("今天讨论卷机神经网落和算发。")
    # '今天讨论卷积神经网络和算法。'

    report = correct_transcript(transcript, hotwords=[{"term": "注意力机制",
                                                        "aliases": ["注义力机制"]}])
    report.text          # 纠正后的全文
    report.edits         # 每一处修改的 before/after/阶段/原因
    report.warnings      # 词表合并时被拒绝的危险条目
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# 内置词表：规范词 -> ASR 常见误写面（方向固定为 误写 -> 规范）
# ---------------------------------------------------------------------------

#: 领域规范词的常见误写。键是“ASR 实际可能产出的错误字符串”，值是规范词。
#: 长的整体误写放在前面也无妨——应用时按键长降序做最长匹配。
BUILTIN_MISREADS: dict[str, str] = {
    # —— 题面原例：卷积神经网络 / 卷机神经网落 ——
    "卷机神经网落": "卷积神经网络",
    "卷机神经网络": "卷积神经网络",
    "卷积神经网落": "卷积神经网络",
    "卷机神精网络": "卷积神经网络",
    "卷积神经网落": "卷积神经网络",
    "卷积神精网络": "卷积神经网络",
    "卷机神经网路": "卷积神经网络",
    # —— 片段级误写 ——
    "卷机": "卷积",
    "神经网落": "神经网络",
    "神精网络": "神经网络",
    "神经网路": "神经网络",
    # —— 题面原例：算法 / 算发（加词表后的回归点）——
    "算发": "算法",
    "算伐": "算法",
    "算珐": "算法",
    # —— 会议/AI 场景常见词，便于直接演示行业词表扩展 ——
    "深度学西": "深度学习",
    "机器学西": "机器学习",
    "语因识别": "语音识别",
    "反向传拨": "反向传播",
    "注意力机治": "注意力机制",
    "注意里机制": "注意力机制",
    "注义力机制": "注意力机制",
    "脉冲神经网落": "脉冲神经网络",
    "数剧": "数据",
    "模形": "模型",
    "参树": "参数",
    "梯渡": "梯度",
    "损失函树": "损失函数",
}

#: 内置人名：规范姓名 -> 常见 ASR 误写/同音变体。
BUILTIN_NAMES: dict[str, tuple[str, ...]] = {
    "张晓萌": (
        "张晓蒙", "张小萌", "张哓萌", "张晓孟", "张晓梦", "张霄萌",
        "张晓盟", "张晓濛", "章晓萌", "张筱萌", "张肖萌", "张晓曚",
    ),
}

#: 同音词消歧对。两个表面形式都是合法词，按上下文选择，不做模糊替换。
HOMOPHONE_PAIRS: tuple[dict[str, Any], ...] = (
    {
        "canonical": "公式",
        "other": "公事",
        "tech_keywords": (
            "卷积", "神经", "网络", "算法", "模型", "数学", "公式", "推导",
            "函数", "参数", "矩阵", "张量", "训练", "数据", "概率", "微积分",
            "线性", "论文", "实验", "语音", "识别", "热词", "词表", "置信",
            "梯度", "损失", "反向传播", "人工智能", "技术", "代码", "程序",
            "芯片", "纪要", "AI", "CNN", "ASR", "RNN", "LSTM", "BERT",
            "GPT", "GPU", "NLP",
        ),
        "admin_keywords": (
            "公事", "办公", "公务", "出差", "报销", "申请", "审批", "领导",
            "部门", "行政", "人事", "请假", "流程", "办理", "盖章", "合同",
            "考勤", "后勤", "财务", "发票", "办事处", "手续",
        ),
    },
)

#: 已知英文术语的规范大小写（键为小写形式）。未登记的英文 token 原样保留。
ENGLISH_CANONICAL: dict[str, str] = {
    "cnn": "CNN", "asr": "ASR", "rnn": "RNN", "lstm": "LSTM", "gru": "GRU",
    "bert": "BERT", "gpt": "GPT", "transformer": "Transformer",
    "pytorch": "PyTorch", "tensorflow": "TensorFlow",
    "gpu": "GPU", "cpu": "CPU", "api": "API", "nlp": "NLP", "ocr": "OCR",
    "tts": "TTS", "ml": "ML", "dl": "DL", "ai": "AI", "json": "JSON",
    "xml": "XML", "pdf": "PDF", "sql": "SQL", "http": "HTTP",
    "https": "HTTPS", "python": "Python", "java": "Java", "linux": "Linux",
    "wsl": "WSL", "cli": "CLI", "sdk": "SDK", "ui": "UI", "ux": "UX",
}

#: 同音/近音混淆组：同一组内的字在 ASR 中常被互换（忽略声调）。
#: 用于对已登记规范词做保守的同音模糊扫描，捕获词表未列出的变体。
SOUND_GROUPS: tuple[str, ...] = (
    "张章彰",            # zhāng
    "晓小筱哓",          # xiǎo
    "萌蒙盟濛曚",        # méng
    "梦孟猛",            # mèng/měng
    "卷娟倦",            # juǎn/juàn
    "积机基激鸡绩迹",    # jī/jí
    "神深",              # shén
    "经京精晶",          # jīng
    "网往王",            # wǎng/wáng
    "络落洛骆",          # luò
    "算蒜",              # suàn
    "法发伐罚",          # fǎ/fā/fá
    "学雪穴",            # xué
    "习席",              # xí
    "语雨与",            # yǔ
    "音因阴",            # yīn
    "识十石",            # shí
)

#: 拉丁 token：字母开头，允许数字与 . + _ -（覆盖 v2.1、QuantFlow-3 等）。
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+._-]*")


@dataclass(frozen=True)
class Edit:
    """一处纠正记录。"""

    before: str
    after: str
    stage: str
    reason: str = ""


@dataclass
class CorrectionReport:
    """整篇文本的纠正结果与审计信息。"""

    text: str
    edits: list[Edit] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.edits)

    def counts_by_stage(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for edit in self.edits:
            counts[edit.stage] = counts.get(edit.stage, 0) + 1
        return counts


# ---------------------------------------------------------------------------
# 词表合并
# ---------------------------------------------------------------------------

def _normalize_hotwords(hotwords: Any) -> list[tuple[str, tuple[str, ...]]]:
    """把多种词表输入形式统一为 ``(规范词, (别名, ...))`` 列表。

    支持：
    - ``["张晓萌", "脉冲调制"]``：纯规范词（无别名）；
    - ``[{"term": "注意力机制", "aliases": ["注义力机制"]}]``；
      也接受键名 ``name`` / ``canonical`` / ``word``；
    - ``{"注意力机制": ["注义力机制", "注意里机制"]}`` 映射。
    """
    if not hotwords:
        return []
    entries: list[tuple[str, tuple[str, ...]]] = []
    if isinstance(hotwords, Mapping):
        for canonical, aliases in hotwords.items():
            if isinstance(aliases, str):
                aliases = (aliases,)
            entries.append((str(canonical), tuple(str(a) for a in aliases)))
        return entries
    if isinstance(hotwords, (str,)):
        return [(hotwords, ())]
    if isinstance(hotwords, Iterable):
        for item in hotwords:
            if isinstance(item, str):
                entries.append((item, ()))
            elif isinstance(item, Mapping):
                canonical = str(
                    item.get("term") or item.get("name")
                    or item.get("canonical") or item.get("word") or ""
                ).strip()
                raw_aliases = (
                    item.get("aliases") or item.get("misreads")
                    or item.get("variants") or ()
                )
                if isinstance(raw_aliases, str):
                    raw_aliases = (raw_aliases,)
                entries.append((canonical, tuple(str(a) for a in raw_aliases)))
            else:
                raise TypeError(f"不支持的热词条目类型: {type(item)!r}")
        return entries
    raise TypeError(f"不支持的 hotwords 类型: {type(hotwords)!r}")


class HotwordEngine:
    """确定性的会议转写纠正器；一个实例可对多轮/多篇文本复用同一词表。"""

    def __init__(
        self,
        hotwords: Any = None,
        *,
        domain: str = "tech",
        fuzzy: bool = True,
    ) -> None:
        self.domain = domain
        self.fuzzy_enabled = fuzzy

        # 受保护的规范词集合：任何情况下都不能被当成“错误面”替换掉。
        self._canonicals: set[str] = set(BUILTIN_MISREADS.values())
        self._canonicals.update(BUILTIN_NAMES.keys())
        for pair in HOMOPHONE_PAIRS:
            self._canonicals.add(pair["canonical"])
            self._canonicals.add(pair["other"])

        # 表面误写 -> 规范词 的全局映射（内置优先，用户词表扩展）。
        self._surface_map: dict[str, str] = dict(BUILTIN_MISREADS)
        for name, aliases in BUILTIN_NAMES.items():
            for alias in aliases:
                self._surface_map.setdefault(alias, name)

        # 模糊同音扫描的候选规范词（上下文消歧对的两个合法词不参与）。
        self._fuzzy_terms: list[str] = sorted(
            set(BUILTIN_MISREADS.values()) | set(BUILTIN_NAMES.keys()),
            key=len,
            reverse=True,
        )

        self.warnings: list[str] = []
        for canonical, aliases in _normalize_hotwords(hotwords):
            if not canonical:
                self.warnings.append("跳过空规范词条目")
                continue
            # 回归防护（题面“加行业词表后算法被改成算发”）：如果用户把一个
            # 已知误写面（如 ``算发``）声明成规范词，说明词表方向整体倒置，
            # 整条隔离，绝不允许它进入规范词/模糊扫描候选。
            builtin_target = BUILTIN_MISREADS.get(canonical)
            if builtin_target is not None and builtin_target != canonical:
                self.warnings.append(
                    f"隔离倒置热词条目 {canonical!r}：它是内置规范词 "
                    f"{builtin_target!r} 的已知误写面，不得作为规范词"
                )
                continue
            self._canonicals.add(canonical)
            if canonical not in self._fuzzy_terms:
                self._fuzzy_terms.append(canonical)
            for alias in aliases:
                if not alias or alias == canonical:
                    continue
                # 回归防护：别名本身是受保护规范词时，说明词表方向倒置
                # （例如 {"term": "算发", "aliases": ["算法"]}），拒绝该映射。
                if alias in self._canonicals and alias != canonical:
                    self.warnings.append(
                        f"拒绝倒置热词映射 {alias!r} -> {canonical!r}："
                        f"{alias!r} 是受保护规范词，纠正方向必须是误写->规范词"
                    )
                    continue
                # 内置映射优先，不允许用户词表覆盖既有纠正口径。
                self._surface_map.setdefault(alias, canonical)
            # 用户新增规范词也参与同音模糊扫描（长词优先排序在每次纠正时保证）。
        self._fuzzy_terms.sort(key=len, reverse=True)

        self._sound_class = self._build_sound_classes()

    @staticmethod
    def _build_sound_classes() -> dict[str, str]:
        classes: dict[str, str] = {}
        for idx, group in enumerate(SOUND_GROUPS):
            for ch in group:
                classes.setdefault(ch, f"g{idx}")
        return classes

    # -- 各修复阶段 ---------------------------------------------------------

    def _fix_english(self, text: str, edits: list[Edit]) -> str:
        def repl(match: re.Match[str]) -> str:
            token = match.group(0)
            canonical = ENGLISH_CANONICAL.get(token.lower())
            if canonical is None or canonical == token:
                return token  # 未知英文原样保留：绝不丢段
            edits.append(Edit(token, canonical, "english", "术语规范大小写"))
            return canonical

        return _LATIN_TOKEN_RE.sub(repl, text)

    def _homophone_pass(self, text: str) -> tuple[str, list[Edit]]:
        """对当前文本做一轮上下文消歧，返回 (新文本, 本轮修改)。"""
        pass_edits: list[Edit] = []
        for pair in HOMOPHONE_PAIRS:
            canon, rival = pair["canonical"], pair["other"]
            if canon not in text and rival not in text:
                continue
            word_re = re.compile(re.escape(canon) + "|" + re.escape(rival))
            # “公式和公事 / 公事与公式 / 公式、公事”这类对举/元描述：
            # 两个词是被并列讨论的对象，不做语境翻转，原样保留。
            protected: list[tuple[int, int]] = []
            coord_re = re.compile(
                r"(" + re.escape(canon) + r"|" + re.escape(rival) + r")"
                r"\s*[和与、及]\s*"
                r"(" + re.escape(canon) + r"|" + re.escape(rival) + r")"
            )
            for coord in coord_re.finditer(text):
                if coord.group(1) != coord.group(2):
                    protected.append((coord.start(1), coord.end(1)))
                    protected.append((coord.start(2), coord.end(2)))
            pieces: list[str] = []
            last = 0
            for match in word_re.finditer(text):
                if any(ps <= match.start() and match.end() <= pe
                       for ps, pe in protected):
                    continue  # 对举中的两个词都保留
                surface = match.group(0)
                window = text[max(0, match.start() - 30): match.end() + 30]
                tech_score = sum(window.count(k) for k in pair["tech_keywords"])
                admin_score = sum(window.count(k) for k in pair["admin_keywords"])
                if tech_score > admin_score:
                    preferred = canon
                    reason = f"技术语境 {tech_score}>{admin_score}"
                elif admin_score > tech_score:
                    preferred = rival
                    reason = f"行政语境 {admin_score}>{tech_score}"
                else:
                    preferred = canon if self.domain == "tech" else rival
                    reason = f"语境平局，按领域默认 {self.domain}"
                if surface != preferred:
                    pass_edits.append(
                        Edit(surface, preferred, "homophone_context", reason))
                    pieces.append(text[last:match.start()])
                    pieces.append(preferred)
                    last = match.end()
            pieces.append(text[last:])
            text = "".join(pieces)
        return text, pass_edits

    def _fix_homophones(self, text: str, edits: list[Edit]) -> str:
        # 语境打分依赖窗口内的词频，而翻转本身会改变词频；迭代到不动点，
        # 保证同一段文本反复纠正结果一致（幂等），最多 10 轮兜底。
        for _ in range(10):
            new_text, pass_edits = self._homophone_pass(text)
            edits.extend(pass_edits)
            if not pass_edits:
                return new_text
            text = new_text
        return text

    def _fix_surface_map(self, text: str, edits: list[Edit]) -> str:
        if not self._surface_map:
            return text
        keys = sorted(self._surface_map, key=len, reverse=True)
        pattern = re.compile("|".join(re.escape(key) for key in keys))

        def repl(match: re.Match[str]) -> str:
            surface = match.group(0)
            canonical = self._surface_map[surface]
            if surface == canonical:
                return surface
            edits.append(Edit(surface, canonical, "hotword", "词表/别名精确匹配"))
            return canonical

        return pattern.sub(repl, text)

    def _sound_pattern(self, term: str) -> re.Pattern[str]:
        parts: list[str] = []
        for ch in term:
            group_id = self._sound_class.get(ch)
            if group_id is None:
                parts.append(re.escape(ch))
            else:
                group = SOUND_GROUPS[int(group_id[1:])]
                parts.append("[" + "".join(re.escape(c) for c in group) + "]")
        return re.compile("".join(parts))

    def _fix_fuzzy_sound(self, text: str, edits: list[Edit]) -> str:
        if not self.fuzzy_enabled:
            return text
        for term in self._fuzzy_terms:
            pattern = self._sound_pattern(term)

            def repl(match: re.Match[str], term: str = term) -> str:
                window = match.group(0)
                if window == term:
                    return window  # 规范词自身，幂等不动
                edits.append(Edit(window, term, "fuzzy_sound", "同音/近音模糊匹配"))
                return term

            text = pattern.sub(repl, text)
        return text

    # -- 对外主入口 ---------------------------------------------------------

    def correct(self, text: str) -> CorrectionReport:
        """纠正整篇转写文本，返回结果文本与审计明细。"""
        if text is None:
            return CorrectionReport(text="", warnings=list(self.warnings))
        edits: list[Edit] = []
        warnings = list(self.warnings)
        # 顺序很重要：先做英文保全、词表/专名精确纠正与同音模糊修复，
        # 让同音词消歧在“已纠正的领域语境”上打分（例如 算发→算法、
        # 卷机神经网落→卷积神经网络 后，技术语境信号才完整）；
        # 同音词阶段放最后并迭代到不动点，保证整体幂等。
        text = self._fix_english(text, edits)
        text = self._fix_surface_map(text, edits)
        text = self._fix_fuzzy_sound(text, edits)
        text = self._fix_homophones(text, edits)
        return CorrectionReport(text=text, edits=edits, warnings=warnings)

    def correct_text(self, text: str) -> str:
        """只返回纠正后的文本。"""
        return self.correct(text).text

    def correct_turns(self, turns: Sequence[str]) -> list[str]:
        """对多轮发言逐轮纠正；共享同一词表与口径，保证专名跨轮一致。"""
        return [self.correct(turn).text for turn in turns]


#: 模块级默认引擎，覆盖内置词表与题面场景；自定义词表请显式实例化。
_DEFAULT_ENGINE = HotwordEngine()


def correct_text(
    text: str,
    hotwords: Any = None,
    *,
    domain: str = "tech",
    fuzzy: bool = True,
) -> str:
    """便捷函数：用内置词表（可选追加行业热词）纠正一段转写文本。"""
    if hotwords is None and domain == "tech" and fuzzy:
        return _DEFAULT_ENGINE.correct(text).text
    return HotwordEngine(hotwords, domain=domain, fuzzy=fuzzy).correct(text).text


def correct_transcript(
    text: str,
    hotwords: Any = None,
    *,
    domain: str = "tech",
    fuzzy: bool = True,
) -> CorrectionReport:
    """便捷函数：纠正并返回带审计明细的 :class:`CorrectionReport`。"""
    if hotwords is None and domain == "tech" and fuzzy:
        return _DEFAULT_ENGINE.correct(text)
    return HotwordEngine(hotwords, domain=domain, fuzzy=fuzzy).correct(text)


def main(argv: Sequence[str] | None = None) -> int:
    """命令行：``python -m ai.hotword "待纠正文本"`` 或管道输入。"""
    args = list(sys.argv[1:] if argv is None else argv)
    text = " ".join(args) if args else sys.stdin.read()
    report = correct_transcript(text)
    sys.stdout.write(report.text)
    if not report.text.endswith(("\n",)):
        sys.stdout.write("\n")
    for warning in report.warnings:
        print(f"[hotword][warning] {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
