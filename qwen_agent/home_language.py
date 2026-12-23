"""Local room commands and grounding, shared with the Qwen tool validator."""

import re
from datetime import datetime, timezone

from home_layout import DEST, ITEMS, ROOMS, SURVEY, TOUR
from home_memory import MOVABLE, STATIONS
from home_plan import HOME_ACTIONS
from world_plan import parse


def normalize(msg):
    return (
        msg.strip()
        .rstrip("。！!？?")
        .replace("储藏室", "储物间")
        .replace("仓库", "储物间")
        .replace("红色的箱子", "红箱")
        .replace("蓝色的箱子", "蓝箱")
        .replace("红色箱子", "红箱")
        .replace("蓝色箱子", "蓝箱")
        .replace("红色箱", "红箱")
        .replace("蓝色箱", "蓝箱")
        .replace("红箱子", "红箱")
        .replace("蓝箱子", "蓝箱")
        .replace("绿色的球", "绿球")
        .replace("绿小球", "绿球")
        .replace("绿色小球", "绿球")
        .replace("绿色球", "绿球")
        .replace("小绿球", "绿球")
        .replace("书柜", "书架")
    )


PICK = r"拿|捡|抓|夹|抬|抱|举|取|拾"
CARRY_WARNING = "步行版只支持行走、观察和导航，不能抓取、搬运、叠衣或挥手。"


def carry_request(msg):
    return bool(
        re.search(
            r"拿|拾|捡|抓|夹|抬|抱|举|搬|带回|带走|带过来|送到|叠|对折|挥手|挥挥手|招手|打个招呼|起身|取回|取来|自主找物",
            msg,
        )
    )


def home_command(msg):
    text = normalize(msg)
    if carry_request(text):
        return []
    if steps := parse(text, HOME_ACTIONS):
        return steps
    text = re.sub(r"^(小千[，, ]*)?(?:请|麻烦你|帮我)?(?:先|那就|那)?", "", text)
    if re.fullmatch(
        r"(?:你)?(?:自己|自主)?(?:去)?(?:逛逛|逛一圈|探索一下|探索|扫描|雷达建图|建图)"
        r"(?:这个房子|整个房子|全屋|房间|周围|一下)?"
        r"(?:[，, ]*(?:看看|记下|告诉我)?(?:有几个房间|有哪些房间|有什么东西|有哪些物品|看到了什么))?"
        r"(?:[，, ]*(?:有什么东西|有哪些物品))?"
        r"[，, ]*(?:逛完|然后|最后|再|并)?(?:回来|返回|回到出发点|返回原地)?(?:告诉我|汇报一下|报告)?",
        text,
    ):
        return [SURVEY]
    if text in (
        "开始建图",
        "探索未知环境",
        "从零建图",
        "开始自主探索",
        "雷达探索",
        "探索全屋",
        "逛一圈",
        "全屋探索",
        "探索所有房间",
    ):
        return [SURVEY]
    if text in ("预设巡检", "巡视全屋", "全屋巡检"):
        return TOUR.copy()
    parts = re.split(r"[，,、 ]*(?:然后|接着|最后|再|，|,|、)[，, ]*", text)
    steps = []
    for part in parts:
        part = re.sub(r"^(?:一直)?跟(?:随|着)", "跟随", part)
        if part in (
            "回来",
            "回去",
            "返回出发点",
            "回到出发点",
            "回家",
            "回到起点",
            "回起点",
            "返回起点",
        ):
            part = "起点"
        if part in HOME_ACTIONS:
            steps.append(part)
            continue
        part = re.sub(r"^(?:去一趟|去|前往|走到|到|走去|回到|回|进入|走向)", "", part)
        part = re.sub(r"(?:旁边|面前|前面|那边|附近|旁)$", "", part)
        for area in ROOMS:
            if part.startswith(area) and len(part) > len(area):
                steps.append(area)
                part = part[len(area) :].removeprefix("里").removeprefix("的")
                break
        part = re.sub(r"^(?:找一找|找找|寻找|找到|找|看看有没有|看看|靠近)", "", part)
        if part in DEST or part in ITEMS or part == "工作台":
            steps.append(part)
        else:
            return []
    return parse(",".join(steps), HOME_ACTIONS)


def past_text(name, record):
    when = (
        datetime.fromtimestamp(record["time"], timezone.utc)
        .astimezone()
        .strftime("%m月%d日 %H:%M")
    )
    if record.get("missing"):
        return f"{name}已离开{record['room']}的旧位置，尚未重新确认。"
    return f"上次在{record['room']}见过{name}（{when}），本轮待确认。"


def recall(msg, state):
    text = normalize(msg)
    if carry_request(text):
        return "未下发新任务。" + CARRY_WARNING
    prior = state.get("prior", {})
    objects = state.get("objects", {})
    if text in (
        "上次看到了什么",
        "上次记住了什么",
        "长期记忆",
        "上次的记忆",
        "上次见过什么",
        "语义地图",
    ):
        records = prior if text != "语义地图" else {**prior, **objects}
        if not records:
            return "还没有记录。"
        return (
            "上次记录，需重新确认。" if text != "语义地图" else "历史与本次观测。"
        ) + "  ".join(
            k + " · " + v["room"] for k, v in records.items() if not v.get("missing")
        )
    for name in (*MOVABLE, *STATIONS):
        if (
            name not in text
            or not re.search("在哪|见过|位置|坐标|上次|哪里|记得", text)
            or re.search("去找|走到|带我|过去", text)
        ):
            continue
        if "上次" in text or "之前" in text:
            return (
                past_text(name, prior[name])
                if name in prior
                else "上次没有记录" + name + "。"
            )
        if name in STATIONS or name == "粉箱" or "坐标" in text:
            rec = objects.get(name)
            if rec and not rec.get("missing"):
                x, y, z = rec["xyz"]
                return f"本轮在{rec['room']}记录到{name}，观测点坐标为 ({x:.2f}, {y:.2f}, {z:.2f}) 米。"
            if rec:
                return past_text(name, rec)
            if name in prior:
                return past_text(name, prior[name])
            return "还没有观察到" + name + "。"
    if text in (
        "探索报告",
        "建图报告",
        "地图进度",
        "探索进度",
        "建图进度",
        "你去了哪些房间",
        "你去了几个房间",
        "探索结果",
    ):
        m = state.get("radar")
        if not m:
            return "目前还没有雷达地图，可以说“自主探索”。"
        if m.get("complete"):
            status = "已定位" if m.get("mode") == "locate" else "已到拍摄点"
        elif m.get("saved"):
            status = "已返航"
        elif state.get("steps", [])[:1] in (["返回拍摄点"], ["继续探索"]):
            status = state["status"]
        elif state.get("steps", [])[:1] != [SURVEY]:
            status = "已中止"
        elif state.get("paused"):
            status = "已暂停"
        else:
            status = "正在返航" if m.get("returning") else "正在探索"
        return (
            f"{status}，已观测 {m['area']:.1f} 平方米，记录 {m['points']:,} 个三维点。"
            + state.get("survey_report", "")
        )
    if text in (
        "你现在在哪",
        "你现在在哪里",
        "你在哪",
        "现在在哪",
        "你在哪里",
        "你在哪个房间",
    ):
        return "我在" + state["room"] + "。"
    if text in ("看到了什么", "你看到了什么", "你能看到什么", "现在看到了什么"):
        return (
            "现在能看到" + "、".join(state["visible"]) + "。"
            if state["visible"]
            else "现在视野里没有识别到可移动物品。"
        )
    if text in (
        "记忆",
        "空间记忆",
        "你记得什么",
        "物品记忆",
        "物品在哪",
        "物品位置",
        "都发现了什么",
    ):
        items = ITEMS
    elif (
        re.search("在哪|在什么地方|位置|在哪里|在哪个房间|见过|记得", text)
        and any(n in text for n in ITEMS)
        and not re.search("去找|带我|过来|走到|过去", text)
    ):
        items = [n for n in ITEMS if n in text]
    else:
        return None
    rows = []
    for n in items:
        if n in state["places"]:
            area = state["places"][n]
            if n in state["visible"]:
                rows.append("现在能看到" + n + "，在" + area + "。")
            else:
                rows.append(
                    f"{state['seen'][n][2]:.0f} 秒前在{area}见过{n}，当前位置待确认。"
                )
        elif n in state["lost"]:
            rows.append(
                n + "已经不在" + state["lost"][n] + "原来的位置，还没重新找到。"
            )
        elif n in prior:
            rows.append(past_text(n, prior[n]))
        else:
            rows.append("我还没见过" + n + "。")
    return " ".join(rows)


def refer(text, previous=None):
    """Resolve a singular pronoun only after an unambiguous indoor object mention."""
    named = [n for n in ITEMS if n in normalize(text)]
    if named:
        return text, named[0] if len(named) == 1 else None
    if previous and "它" in text and "它们" not in text:
        return text.replace("它", previous), previous
    return text, None
