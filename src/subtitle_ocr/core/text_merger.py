"""Text comparisons for event boundaries and chronological ordering of roles."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..models import RoiRole, SubtitleEntry

_PUNCT_STRIP_RE = re.compile(r"[\s\u3000.,!?;:'\"`~·•，。！？；：、‘’“”（）()【】\[\]<>《》…—\-_]+")

# Curated Traditional/Simplified/Shinjitai equivalence map used strictly for comparison.
_CJK_VARIANT_MAP: dict[str, str] = {
    "減": "减", "別": "别", "麼": "么", "這": "这", "說": "说", "國": "国",
    "學": "学", "體": "体", "氣": "气", "駅": "驿", "驛": "驿", "塩": "盐",
    "鹽": "盐", "黒": "黑", "変": "变", "變": "变", "読": "读", "讀": "读",
    "楽": "乐", "樂": "乐", "対": "对", "對": "对", "実": "实", "實": "实",
    "會": "会", "來": "来", "時": "时", "點": "点", "聽": "听", "聴": "听",
    "見": "见", "親": "亲", "觀": "观", "観": "观", "關": "关", "関": "关",
    "開": "开", "門": "门", "問": "问", "間": "间", "東": "东", "車": "车",
    "馬": "马", "長": "长", "張": "张", "話": "话", "語": "语", "請": "请",
    "誰": "谁", "謝": "谢", "讓": "让", "譲": "让", "認": "认", "識": "识",
    "記": "记", "許": "许", "設": "设", "試": "试", "該": "该", "調": "调",
    "談": "谈", "論": "论", "寫": "写", "買": "买", "賣": "卖", "売": "卖",
    "頭": "头", "題": "题", "顏": "颜", "顔": "颜", "風": "风", "飛": "飞",
    "飯": "饭", "飲": "饮", "館": "馆", "魚": "鱼", "鳥": "鸟", "麵": "面",
    "麪": "面", "黃": "黄", "齊": "齐", "斉": "齐", "龍": "龙", "竜": "龙",
    "龜": "龟", "亀": "龟", "萬": "万", "與": "与", "專": "专", "専": "专",
    "業": "业", "兩": "两", "嚴": "严", "厳": "严", "個": "个", "臨": "临",
    "為": "为", "偽": "伪", "舉": "举", "挙": "举", "義": "义", "烏": "乌",
    "亂": "乱", "爭": "争", "亞": "亚", "亜": "亚", "產": "产", "僅": "仅",
    "從": "从", "傳": "传", "伝": "传", "傷": "伤", "倫": "伦", "餘": "余",
    "側": "侧", "偵": "侦", "備": "备", "優": "优", "兒": "儿", "児": "儿",
    "兌": "兑", "黨": "党", "蘭": "兰", "軍": "军", "農": "农", "準": "准",
    "決": "决", "況": "况", "淨": "净", "幾": "几", "創": "创", "剛": "刚",
    "劇": "剧", "劍": "剑", "剣": "剑", "動": "动", "務": "务", "勝": "胜",
    "勞": "劳", "労": "劳", "勢": "势", "區": "区", "醫": "医", "華": "华",
    "協": "协", "單": "单", "単": "单", "衛": "卫", "卻": "却", "歷": "历",
    "曆": "历", "壓": "压", "圧": "压", "厭": "厌", "參": "参", "雙": "双",
    "發": "发", "発": "发", "髮": "发", "號": "号", "嗎": "吗", "響": "响",
    "圖": "图", "図": "图", "圓": "圆", "円": "圆", "團": "团", "団": "团",
    "園": "园", "場": "场", "壞": "坏", "報": "报", "聲": "声", "處": "处",
    "処": "处", "夠": "够", "夢": "梦", "獎": "奖", "奧": "奥", "媽": "妈",
    "寶": "宝", "審": "审", "導": "导", "將": "将", "尋": "寻", "層": "层",
    "屬": "属", "歲": "岁", "歳": "岁", "島": "岛", "師": "师", "帶": "带",
    "幫": "帮", "廣": "广", "広": "广", "應": "应", "応": "应", "當": "当",
    "錄": "录", "總": "总", "総": "总", "愛": "爱", "態": "态", "懷": "怀",
    "戰": "战", "戦": "战", "戲": "戏", "戶": "户", "護": "护", "擔": "担",
    "擇": "择", "擊": "击", "撃": "击", "數": "数", "斷": "断", "無": "无",
    "舊": "旧", "書": "书", "機": "机", "條": "条", "極": "极", "構": "构",
    "標": "标", "樣": "样", "様": "样", "檢": "检", "検": "检", "權": "权",
    "権": "权", "歡": "欢", "歓": "欢", "歸": "归", "帰": "归", "漢": "汉",
    "沒": "没", "淚": "泪", "溫": "温", "測": "测", "滿": "满", "満": "满",
    "熱": "热", "獨": "独", "現": "现", "環": "环", "電": "电", "畫": "画",
    "異": "异", "盡": "尽", "儘": "尽", "確": "确", "離": "离", "種": "种",
    "積": "积", "穩": "稳", "競": "竞", "簡": "简", "節": "节", "約": "约",
    "級": "级", "組": "组", "經": "经", "経": "经", "結": "结", "給": "给",
    "統": "统", "繼": "继", "續": "续", "続": "续", "維": "维", "網": "网",
    "緊": "紧", "線": "线", "練": "练", "職": "职", "聯": "联", "腦": "脑",
    "脳": "脑", "臉": "脸", "興": "兴", "藝": "艺", "芸": "艺", "藥": "药",
    "薬": "药", "藍": "蓝", "裏": "里", "裡": "里", "補": "补", "裝": "装",
    "製": "制", "複": "复", "復": "复", "視": "视", "覺": "觉", "覚": "觉",
    "計": "计", "訊": "讯", "訴": "诉", "證": "证", "評": "评", "詞": "词",
    "詩": "诗", "詳": "详", "課": "课", "諸": "诸", "講": "讲", "譯": "译",
    "訳": "译", "議": "议", "貝": "贝", "財": "财", "責": "责", "貴": "贵",
    "費": "费", "貼": "贴", "資": "资", "質": "质", "賺": "赚", "贏": "赢",
    "趕": "赶", "轉": "转", "転": "转", "輕": "轻", "軽": "轻", "輪": "轮",
    "輸": "输", "辦": "办", "辭": "辞", "邊": "边", "辺": "边", "達": "达",
    "違": "违", "遠": "远", "適": "适", "選": "选", "還": "还", "進": "进",
    "連": "连", "運": "运", "過": "过", "錯": "错", "錢": "钱", "鐘": "钟",
    "鍾": "钟", "鐵": "铁", "鉄": "铁", "閃": "闪", "閉": "闭", "難": "难",
    "雲": "云", "靈": "灵", "霊": "灵", "靜": "静", "頂": "顶", "項": "项",
    "順": "顺", "須": "须", "預": "预", "領": "领", "願": "愿", "類": "类",
    "顯": "显", "顕": "显", "驗": "验", "験": "验", "驅": "驱", "駆": "驱",
    "澤": "泽", "沢": "泽", "濱": "滨", "浜": "滨", "淺": "浅", "濟": "济",
    "済": "济", "燈": "灯", "燒": "烧", "焼": "烧", "獸": "兽", "獣": "兽",
    "縣": "县", "県": "县", "禮": "礼", "稱": "称", "繪": "绘", "絵": "绘",
    "纖": "纤", "繊": "纤", "臟": "脏", "臓": "脏", "豐": "丰", "豊": "丰",
    "遲": "迟", "遅": "迟", "鎮": "镇", "鎭": "镇", "隱": "隐", "隠": "隐",
    "雜": "杂", "雑": "杂", "賴": "赖", "頼": "赖", "騷": "骚", "騒": "骚",
    "齒": "齿", "歯": "齿", "麥": "麦", "櫻": "樱", "桜": "樱", "殘": "残",
    "殺": "杀", "榮": "荣", "栄": "荣", "價": "价", "価": "价", "仮": "假",
    "仏": "佛", "戀": "恋", "曉": "晓", "暁": "晓", "齋": "斋", "斎": "斋",
    "狹": "狭", "効": "效", "勵": "励", "營": "营", "営": "营", "払": "拂",
    "臺": "台", "檯": "台", "颱": "台", "妳": "你", "醬": "酱", "後": "后",
    "於": "于", "並": "并", "併": "并", "乾": "干", "幹": "干", "隻": "只",
    "週": "周", "遊": "游", "傢": "家", "鬆": "松", "範": "范", "醜": "丑",
    "藉": "借", "彙": "汇", "匯": "汇", "夥": "伙", "嚐": "尝", "託": "托",
    "註": "注", "係": "系", "繫": "系", "穀": "谷", "佔": "占", "緻": "致",
    "鬱": "郁", "迴": "回", "濕": "湿", "溼": "湿", "瀰": "弥", "彌": "弥",
    "牆": "墙", "妝": "妆", "婦": "妇", "孫": "孙", "寢": "寝", "寬": "宽",
    "寵": "宠", "爾": "尔", "塵": "尘", "屆": "届", "岡": "冈", "嵐": "岚",
    "嶺": "岭", "嶽": "岳", "幣": "币", "帥": "帅", "庫": "库", "廳": "厅",
    "慶": "庆", "強": "强", "彈": "弹", "徹": "彻", "徵": "征", "憂": "忧",
    "憲": "宪", "拋": "抛", "掃": "扫", "換": "换", "損": "损", "搖": "摇",
    "據": "据", "擠": "挤", "擬": "拟", "擴": "扩", "擺": "摆", "擾": "扰",
    "攝": "摄", "敵": "敌", "暢": "畅", "暫": "暂", "術": "术", "樹": "树",
    "橋": "桥", "畢": "毕", "溝": "沟", "潔": "洁", "潛": "潜", "濃": "浓",
    "濤": "涛", "濫": "滥", "滅": "灭", "爺": "爷", "獲": "获", "獻": "献",
    "蓋": "盖", "盤": "盘", "監": "监", "眾": "众", "睜": "睁", "碼": "码",
    "礎": "础", "窮": "穷", "筆": "笔", "築": "筑", "糧": "粮", "紅": "红",
    "紀": "纪", "純": "纯", "紙": "纸", "紛": "纷", "細": "细", "終": "终",
    "絲": "丝", "綴": "缀", "緣": "缘", "編": "编", "緩": "缓", "緬": "缅",
    "績": "绩", "織": "织", "繞": "绕", "罰": "罚", "罷": "罢", "羅": "罗",
    "習": "习", "聰": "聪", "腳": "脚", "艦": "舰", "葉": "叶", "蘇": "苏",
    "虛": "虚", "虧": "亏", "蟲": "虫", "褲": "裤", "規": "规", "覽": "览",
    "訂": "订", "討": "讨", "診": "诊", "誤": "误", "諾": "诺", "謀": "谋",
    "謠": "谣", "謹": "谨", "譽": "誉", "讚": "赞", "負": "负", "貢": "贡",
    "貨": "货", "貪": "贪", "貫": "贯", "賀": "贺", "賈": "贾", "賓": "宾",
    "賞": "赏", "賢": "贤", "賬": "账", "賽": "赛", "贊": "赞", "趙": "赵",
    "趨": "趋", "躍": "跃", "軌": "轨", "軒": "轩", "軟": "软", "較": "较",
    "載": "载", "輔": "辅", "輛": "辆", "輝": "辉", "輩": "辈", "輯": "辑",
    "轟": "轰", "遙": "遥", "遺": "遗", "邏": "逻", "鄰": "邻", "鄧": "邓",
    "鄭": "郑", "釋": "释", "錫": "锡", "錦": "锦", "鍵": "键", "鏡": "镜",
    "陽": "阳", "陰": "阴", "階": "阶", "際": "际", "雖": "虽", "霧": "雾",
    "韋": "韦", "韓": "韩", "頗": "颇", "頻": "频", "顆": "颗", "額": "额",
    "飄": "飘", "飾": "饰", "飽": "饱", "餅": "饼", "養": "养", "駐": "驻",
    "駕": "驾", "駝": "驼", "騎": "骑", "騙": "骗", "驚": "惊", "魯": "鲁",
    "鮮": "鲜", "鳴": "鸣", "鳳": "凤", "鴨": "鸭", "鴻": "鸿", "鵝": "鹅",
    "鷹": "鹰", "麗": "丽",
}
_CJK_VARIANT_TRANS = str.maketrans(_CJK_VARIANT_MAP)


def fold_cjk_variants_for_compare(text: str) -> str:
    """Fold Traditional/Simplified/Shinjitai CJK variants strictly for comparison."""
    return (text or "").translate(_CJK_VARIANT_TRANS)


def normalize_for_compare(text: str, fold_cjk_variants: bool = False) -> str:
    """Normalize text for similarity matching across adjacent frames."""
    raw = fold_cjk_variants_for_compare(text) if fold_cjk_variants else (text or "")
    stripped = _PUNCT_STRIP_RE.sub("", raw)
    return stripped.lower()


def text_similarity(a: str, b: str, fold_cjk_variants: bool = False) -> float:
    """Return similarity ratio in [0.0, 1.0] between two recognized strings."""
    na = normalize_for_compare(a, fold_cjk_variants=fold_cjk_variants)
    nb = normalize_for_compare(b, fold_cjk_variants=fold_cjk_variants)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def _match_superset_line_indices(
    cand_lines: list[str],
    base_lines: list[str],
    fold_cjk_variants: bool = False,
) -> set[int] | None:
    """Match each non-empty base line to a distinct candidate line; return matched indices."""
    used: set[int] = set()
    for bl in base_lines:
        if not normalize_for_compare(bl, fold_cjk_variants=fold_cjk_variants):
            return None
        best_idx = -1
        best_sim = 0.0
        for ci, cl in enumerate(cand_lines):
            if ci in used or not normalize_for_compare(cl, fold_cjk_variants=fold_cjk_variants):
                continue
            sim = text_similarity(cl, bl, fold_cjk_variants=fold_cjk_variants)
            if sim >= 0.85 and sim > best_sim:
                best_sim = sim
                best_idx = ci
        if best_idx < 0:
            return None
        used.add(best_idx)
    return used


def is_strict_line_superset(
    candidate: str, base: str, fold_cjk_variants: bool = False
) -> bool:
    """Return True when ``candidate`` has strictly more lines and preserves every line in ``base``."""
    cand_lines = [ln.strip() for ln in candidate.splitlines() if ln.strip()]
    base_lines = [ln.strip() for ln in base.splitlines() if ln.strip()]
    if not (len(cand_lines) > len(base_lines) >= 1):
        return False
    return _match_superset_line_indices(cand_lines, base_lines, fold_cjk_variants=fold_cjk_variants) is not None


def matches_boundary_text(
    frame_text: str,
    rep_text: str,
    similarity_threshold: float,
    neighbor_text: str = "",
) -> bool:
    """Return True when Stage 2 boundary frame text matches ``rep_text`` (or its non-ambiguous line subset)."""
    clean = (frame_text or "").strip()
    if not clean or not rep_text:
        return False
    if text_similarity(clean, rep_text) >= similarity_threshold:
        return True
    if not (
        is_strict_line_superset(rep_text, clean)
        or is_strict_line_superset(clean, rep_text)
    ):
        return False
    if neighbor_text:
        if (
            text_similarity(clean, neighbor_text) >= similarity_threshold
            or is_strict_line_superset(neighbor_text, clean)
            or is_strict_line_superset(clean, neighbor_text)
        ):
            return False
    return True


def merge_role_entries(entries_by_role: dict[RoiRole, list[SubtitleEntry]]) -> list[SubtitleEntry]:
    """Combine MAIN and TOP_NOTE entries sorted chronologically."""
    combined: list[SubtitleEntry] = []
    for role_entries in entries_by_role.values():
        combined.extend(role_entries)

    role_order = {RoiRole.MAIN: 0, RoiRole.TOP_NOTE: 1}
    combined.sort(key=lambda e: (round(e.start_sec, 3), round(e.end_sec, 3), role_order[e.role]))
    return combined
