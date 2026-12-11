"""题面六类 ASR 故障的行为测试：ai.hotword 真实文本修复层。

运行：python3 -m pytest tests/test_hotword.py -q
（与官方 tests/test_objectives.py 同仓共存，互不依赖。）
"""

from ai import hotword as hw


# 1) 专业词整体误写：卷机神经网落 -> 卷积神经网络
def test_issue1_domain_term_miswritten():
    report = hw.correct_transcript("今天我们讨论卷机神经网落的优化方案。")
    assert "卷积神经网络" in report.text
    assert "卷机神经网落" not in report.text
    assert any(e.before == "卷机神经网落" and e.after == "卷积神经网络"
               and e.stage == "hotword" for e in report.edits)
    # 片段级误写与回归点 算发 -> 算法 同时修复
    text = hw.correct_text("卷机神经网落里的算发需要优化。")
    assert text == "卷积神经网络里的算法需要优化。"


# 2) 人名张晓萌十次错八次：全部变体统一为规范姓名
def test_issue2_person_name_high_frequency_errors():
    mentions = [
        "张晓萌", "张晓蒙", "张小萌", "张哓萌", "张晓孟",
        "张晓梦", "张晓蒙", "张小萌", "张哓萌", "张晓萌",
    ]
    wrong = sum(1 for name in mentions if name != "张晓萌")
    assert wrong == 8  # 题面口径：十次里错八次（仅 2 次写对）
    transcript = "。".join(f"第{i + 1}轮，{name}发言。" for i, name in enumerate(mentions))
    report = hw.correct_transcript(transcript)
    assert report.text.count("张晓萌") == 10
    for variant in ("张晓蒙", "张小萌", "张哓萌", "张晓孟", "张晓梦"):
        assert variant not in report.text
    # 确定性：同一输入多次结果一致
    assert hw.correct_text(transcript) == report.text


# 3) 同音词 公式 / 公事 按语境确定性选择
def test_issue3_homophone_context_disambiguation():
    # 技术语境里的 公事（ASR 选错）应改为 公式
    tech = hw.correct_text("我们用数学公事来推导这个公式。")
    assert "数学公式" in tech
    assert "公事" not in tech
    # 行政语境里正确的 公事 必须保留
    admin = hw.correct_text("张晓萌说下午的公事要去行政部门办理出差报销。")
    assert "公事" in admin
    assert "公式" not in admin
    # 行政语境里被错写成 公式 的应改回 公事
    flipped = hw.correct_text("行政公式流程需要领导审批。")
    assert "行政公事流程" in flipped
    # 平局不臆改：孤立的 gongshi 无上下文时保持原写法
    assert hw.correct_text("公式") == "公式"
    assert hw.correct_text("公事") == "公事"
    # “公式和公事”这类对举/元描述是被讨论的两个对象，原样保留不翻转
    contrast = hw.correct_text("同音词里公式和公事总是被选错。")
    assert "公式和公事" in contrast
    assert hw.correct_text("公式、公事要分清。") == "公式、公事要分清。"


# 4) 加行业词表不引发回归：算发 仍被纠正为 算法，新词表正常生效
def test_issue4_hotword_table_no_regression():
    industry = [
        {"term": "注意力机制", "aliases": ["注义力机制", "注意里机制"]},
        {"term": "脉冲神经网络", "aliases": ["脉冲神经网落"]},
        {"term": "脉冲调制", "aliases": ["脉冲调治"]},
    ]
    text = "接入行业词表后，卷机神经网落的算发又出现了，" \
           "注意力机制被写成注义力机制，脉冲神经网落也错了，" \
           "脉冲调治这个新词也要生效。"
    report = hw.correct_transcript(text, hotwords=industry)
    assert "卷积神经网络" in report.text
    assert "算法" in report.text and "算发" not in report.text
    assert "注意力机制" in report.text and "注义力机制" not in report.text
    assert "脉冲神经网络" in report.text and "脉冲神经网落" not in report.text
    assert "脉冲调制" in report.text and "脉冲调治" not in report.text

    # 倒置/危险词表（把规范词当作误写面）必须被拒绝，内置纠正不受影响
    bad = [{"term": "算发", "aliases": ["算法"]}]
    bad_report = hw.correct_transcript("算法和算发都要正确。", hotwords=bad)
    assert bad_report.warnings, "倒置热词映射应产生告警"
    assert "算发" not in bad_report.text
    assert bad_report.text.count("算法") == 2


# 5) 中英混说：英文整段不丢失，已知术语规范大小写
def test_issue5_mixed_chinese_english_preserved():
    text = "我们的 cnn 模型用 asr 数据训练，BERT 与 Transformer 端到端跑通。"
    out = hw.correct_text(text)
    for token in ("CNN", "ASR", "BERT", "Transformer"):
        assert token in out, token
    assert "cnn" not in out and "asr" not in out
    # 未知英文/版本号/带连字符的型号原样保留，不丢段、不改写
    mixed = "这个项目用了 QuantFlow-3 引擎和 v2.1 接口，共 3 个模块。"
    out2 = hw.correct_text(mixed)
    assert "QuantFlow-3" in out2
    assert "v2.1" in out2
    assert "3 个模块" in out2


# 6) 同一专名跨轮/前后写法一致，且纠正结果幂等
def test_issue6_cross_occurrence_consistency_and_idempotent():
    turns = [
        "张晓萌先把卷机神经网落改对了。",
        "第二轮张晓蒙负责复核。",
        "后面张哓萌又提到算发问题。",
        "最终张小萌确认了算法结论。",
    ]
    engine = hw.HotwordEngine()
    fixed = engine.correct_turns(turns)
    joined = "".join(fixed)
    assert joined.count("张晓萌") == 4
    for turn in fixed:
        assert not any(v in turn for v in ("张晓蒙", "张哓萌", "张小萌", "张晓孟"))
    assert "卷积神经网络" in fixed[0]
    assert "算法" in fixed[2] and "算法" in fixed[3]
    # 对纠正后的文本再次处理必须逐字不变（幂等）
    assert [engine.correct_text(t) for t in fixed] == fixed
    assert hw.correct_text("".join(fixed)) == "".join(fixed)


# 附加：空/None 输入与确定性
def test_extra_empty_and_deterministic():
    assert hw.correct_text("") == ""
    assert hw.correct_transcript(None).text == ""
    text = "卷机神经网落里张晓蒙说算发和数学公式。"
    first = hw.correct_text(text)
    for _ in range(5):
        assert hw.correct_text(text) == first
