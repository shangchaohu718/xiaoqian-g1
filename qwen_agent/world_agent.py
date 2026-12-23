"""Short local commands or Qwen-Agent planning. A plan is not a completion receipt."""

import json
import re

from agent import tool
from home_language import CARRY_WARNING, PICK, carry_request, home_command
from home_plan import HOME_ACTIONS
from world_plan import ACTIONS, parse


def shortcut(message, home=False):
    if home:
        indoor = home_command(message)
        if indoor:
            return indoor
    text = message.strip().rstrip("。！!")
    if text in ("停", "停止", "停下", "取消任务", "别走了"):
        return ["停止"]
    if text in ("状态", "观察", "当前状态", "你在哪"):
        return ["观察"]
    if parse(text):
        return parse(text)
    text = re.sub(r"^(小千[，, ]*)?(请)?(先)?", "", text)
    tokens = re.split(r"(?:[，,、 ]*)(?:然后|接着|最后|再|，|,|、)[，, ]*", text)
    plan = []
    for s in tokens:
        s = s.strip()
        s = {
            "回去": "起点",
            "回来": "起点",
            "回到出发点": "起点",
            "原地转身": "转身",
            "向左转": "左转",
            "向右转": "右转",
            "往前走一米": "前进",
            "后退一米": "后退",
            "掉头": "转身",
        }.get(s, s)
        match = re.fullmatch(
            r"(?:去|走到|到|回到|回|走向|靠近|前往)?(红色?箱子?|蓝色?箱子?|起点|绿点|黄点)(?:那边|附近|旁边|前面|旁)?",
            s,
        )
        if match:
            s = match[1].replace("色", "").replace("子", "")
        follow = re.fullmatch(r"(?:一直)?跟(?:随|着)(红|蓝)色?箱子?", s)
        if follow:
            s = "跟随" + follow[1] + "箱"
        if s in ("去工作台", "走到工作台", "去工作台前"):
            s = "工作台"
        if s not in ACTIONS:
            return []
        plan.append(s)
    return parse(",".join(plan))


def describe(state):
    view = {
        k: state[k]
        for k in (
            "t",
            "pos",
            "yaw",
            "paused",
            "seen",
            "room",
            "places",
            "visited",
            "scanned",
            "survey_report",
            "lost",
            "visible",
            "hands",
            "phase",
            "status",
            "done",
            "steps",
            "problem",
            "recoveries",
            "dist",
            "review",
        )
        if k in state
    }
    if "prior" in state:
        view["prior"] = {
            k: (v["room"] if not v.get("missing") else "旧位置已空")
            for k, v in state["prior"].items()
        }
        view["objects"] = {
            k: v["room"]
            for k, v in state.get("objects", {}).items()
            if not v.get("missing")
        }
    view["events"] = state.get("events", [])[-8:]
    return json.dumps(view, ensure_ascii=False)


def check_intent(question, steps):
    if carry_request(question):
        return CARRY_WARNING
    if re.search(
        r"(回到?|返回|回去).{0,4}(出发|起点|原点|原地)|最后回来", question
    ) and steps[-1] not in ("起点", "自主探索"):
        return "用户要求返回，最后一步必须是起点。"
    for direction in ("左转", "右转"):
        if direction in question and direction not in steps:
            return f"遗漏了{direction}。"
    if "两个箱" in question or "两个盒" in question:
        boxes = [s for s in steps if s in ("红箱", "蓝箱")]
        if set(boxes) != {"红箱", "蓝箱"}:
            return "走访两个箱子要用红箱、蓝箱，不能用转向代替。"
        if re.search("蓝[色箱]*在前|先.{0,3}蓝", question) and boxes[0] != "蓝箱":
            return "蓝箱在前。"
        if re.search("红[色箱]*在前|先.{0,3}红", question) and boxes[0] != "红箱":
            return "红箱在前。"
    return ""


def interpret(engine, question, read_state, cancel, emit, history):
    from harness import run

    indoor = "room" in read_state()
    if carry_request(question) or re.search("收拾|打扫|整理|清理", question):
        return [], CARRY_WARNING
    engine.start(emit, cancel)
    emit("status", "本机 Qwen4 正在规划")
    actions = HOME_ACTIONS if indoor else ACTIONS
    decision = []
    errors = []

    def execute(name, args, game):
        if cancel.is_set():
            return "本轮已取消。"
        if name == "observe_world" and not args:
            return describe(read_state())
        if name == "queue_mission" and set(args) == {"steps"}:
            steps = parse(args["steps"], actions)
            mismatch = (
                check_intent(question, steps)
                if steps
                else "参数必须是用逗号分隔的有效中文技能名，跟随只能放在最后。"
            )
            if (
                indoor
                and steps
                and re.search("自主探索|雷达建图|从零建图|未知环境", question)
                and "自主探索" not in steps
            ):
                mismatch = "用户要求用雷达自主探索，请提交自主探索技能。"
            if mismatch:
                errors.append(mismatch)
                return mismatch + "请重新提交。"
            if decision:
                return "本轮已经提交过计划。"
            decision.extend(steps)
            return "待调度，尚未执行。不得声称已经完成。"
        return "参数错误。"

    system = """你是小千，运行在本地 MuJoCo 步行仿真里。只支持导航、观察和跟随。用户要求行动时调用一次 queue_mission，按顺序提交列表里的技能。询问状态只观察。不要声称已经完成任务。禁止把抓取、搬运、挥手等要求转换为行走。红箱和蓝箱表示寻找并走近，看红箱表示转向。起点表示返回，跟随只能放在最后。"""
    if indoor:
        system += "去书房找蓝箱然后回来可提交 书房,蓝箱,起点。用户要求雷达建图时单独提交自主探索。历史记录只作线索。"
    system += "当前世界快照 " + describe(read_state())
    schemas = [
        tool("observe_world", "查看实时状态、位置、进度和最近事件")["function"],
        tool(
            "queue_mission",
            "最多10步，steps 用逗号连接以下技能名，保留用户给定顺序。"
            + "、".join(actions),
            steps="string",
        )["function"],
    ]
    msgs = []
    for q, a in history[-3:]:
        msgs.extend(
            [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        )
    msgs.append({"role": "user", "content": question})
    answer = run(engine.url, engine.key, system, msgs, schemas, execute, {}, emit)
    if cancel.is_set():
        return [], "已取消。"
    if decision:
        return decision, ""
    if errors:
        return [], "未下发新任务。" + errors[-1]
    # Only a server event may acknowledge a plan. Treat model prose as
    # advisory, and never present an ungrounded action report in the console.
    if (
        not re.search(
            r"[?？吗呢嘛]|怎么|为何|为什么|能否|能不能|什么|哪里|如何|介绍|解释",
            question,
        )
        or re.search(
            PICK + r"|搬|抬|走到|回到|过去|挥手|去看看|前往|转身|跟随|探索|建图|出发",
            question,
        )
        or re.search(
            r"提交|接收|下发|入队|执行|安排|完成|成功|出发|正在|已|马上|这就|准备去|现在去|我会|我将|收到|开始|搞定|办好|任务队列|queued|submitted|done",
            answer,
            re.IGNORECASE,
        )
    ):
        return [], "未下发新任务。没有生成有效的技能计划。"
    return [], "未下发新任务。" + answer


def review_key(state):
    gate = state.get("review")
    if gate:
        return state["epoch"], state["id"], gate["serial"]
    return None


def review(engine, read_state, key, cancel, emit):
    """Ask the local model for one allowed transition. Never parse prose as an action."""
    from harness import run

    def current():
        state = read_state()
        return state if not cancel.is_set() and review_key(state) == key else None

    snapshot = current()
    if not snapshot:
        return None
    engine.start(emit, cancel)
    snapshot = current()
    if not snapshot:
        return None
    gate = snapshot["review"]
    emit("status", "Qwen-Agent · " + gate["kind"] + " · 正在选择下一步")
    choices = gate["options"]
    decision = []

    def execute(name, args, game):
        state = current()
        if not state:
            return "决策已失效。"
        if name == "observe_world" and not args:
            return describe(state)
        if name == "skill_history" and not args:
            return json.dumps(state.get("experience", []), ensure_ascii=False)
        if name == "choose_next" and set(args) == {"choice"}:
            if decision:
                return "已经选择，不可重复操作。"
            if args["choice"] not in choices:
                return "选项无效，请从以下选项中选一个：" + "、".join(choices)
            decision.append(args["choice"])
            return "选择已记录，等待仿真复核。请结束回答。"
        return "工具参数错误。"

    system = """你是小千，负责根据实际结果选择仿真机器人的下一步。必须调用一次 choose_next，不要只输出文字。每次只能选一个给定选项。核对计划时，steps 已由用户明确指定，机器人站稳选继续。下一步模式中，上一步核验通过且机器人站稳时选继续。可查询 skill_history 了解历史效果，历史不代表当前状态。失去平衡、没有可行方案时选择停止。"""
    tools = [
        tool("observe_world", "查看当前观测")["function"],
        tool("skill_history", "最近八次技能结果和策略")["function"],
        tool(
            "choose_next",
            "选择下一步，choice 必须完全等于以下一项：" + "、".join(choices),
            choice="string",
        )["function"],
    ]
    if gate["kind"] in ("核对计划", "下一步"):
        # Completion is already checked by the physics owner. Avoid a second
        # model round trip to fetch unrelated historical attempts.
        tools = tools[-1:]
        system = "你是小千。用 choose_next 复核用户的仿真计划。phase 为 riding 且计划可继续时选继续。实际执行结果由仿真核验。失去平衡时选停止。"
    tools[-1]["parameters"]["properties"]["choice"]["enum"] = choices
    # Keep the cold prompt small. Full RGB-D observations and past results are tools.
    view = {
        k: snapshot[k]
        for k in ("room", "phase", "pos", "seen", "done", "steps", "review")
        if k in snapshot
    }
    prompt = "本次复核 " + json.dumps(view, ensure_ascii=False, separators=(",", ":"))
    run(
        engine.url,
        engine.key,
        system,
        [{"role": "user", "content": prompt}],
        tools,
        execute,
        {},
        emit,
        decision_ready=lambda: bool(decision) or current() is None,
    )
    if not current():
        return None
    if not decision:
        raise RuntimeError("小千没有调用有效的决策工具")
    return decision[0]
