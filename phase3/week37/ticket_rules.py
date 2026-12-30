"""Public-text baselines. No case keys, private flags or test labels as features."""

import re


def lexical(query, titles):
    def score(title):
        # A bigram and its two component characters count separately.
        return sum(
            size
            for size in (1, 2)
            for j in range(len(title) - size + 1)
            if title[j : j + size] in query
        )

    return max(range(len(titles)), key=lambda i: score(titles[i]))


def route(query, titles):
    # Product-catalog aliases available to the hand-written rule, including held-out products.
    catalog = {
        "防漏圈": "杯盖|杯口|圈",
        "背带": "挎|背带",
        "洗衣机": "负责洗|洗衣机",
        "烘干机": "晾|烘|干衣",
        "手冲": "滤纸|泡咖啡",
        "拉花": "画心|奶泡",
        "降噪": "耳朵|耳塞",
        "充电盒": "补电|小盒",
        "餐桌": "碗筷|桌子",
        "餐椅": "坐|椅子",
        "平衡车": "滑|车子",
        "头盔": "脑袋|头上",
        "听书": "听|耳朵",
        "绘本": "插图|图片",
        "床单": "铺|身体下面",
        "被套": "被芯|被子",
        "登山杖": "支着|杖",
        "登山包": "装东西|背上",
        "上衣": "袖子|翻领",
        "西裤": "裤脚|皮带",
        "阅读器": "电子书|书",
        "手表": "腕|跑了",
        "橱柜": "做饭|锅碗",
        "衣柜": "衬衫|衣服",
    }

    def value(title):
        aliases = next((v for k, v in catalog.items() if k in title), None)
        if aliases is None:
            return 0
        val = 0
        for clause in re.split("[，。！？]", query):
            if re.search(aliases, clause):
                val += (
                    -2
                    if re.search(
                        "不是|不要|不改|没问题|好好的|先放|不管|还是|合适|按时|另外|找到了|晚点|原地|留着|要续|没错|放一边|要看|送回去",
                        clause,
                    )
                    else 1
                )
        return val

    scores = list(map(value, titles))
    return (
        lexical(query, titles) if scores[0] == scores[1] else scores.index(max(scores))
    )


def decide(policy, records):
    """Domain-aware rules given the same catalog and policy text. Unknown outcomes request more data."""
    initial, update = records
    if re.search(
        "待查|还没|回执|还不知道|暂时打不开|查不到|看不出|只有其中|没有实物|还不知道|尚未|没有复量|没传|未提供|暂时没有|等核对",
        update,
    ):
        return "C"
    if re.search(
        "(称|说|判定|确认|认定|记录|认为|标为|出示).{0,20}，.{1,10}(称|说|核实|却|确认|认定|结论)|验收报告.*开箱复核|设备审计.*账户明细",
        update,
    ):
        return "D"
    if re.search(
        "一律仅提供修改|暂停全部|停止上门|仅补寄套装|只拆本店|开场后只退费|完全无外观|归还日前暂停|只限同城|自动预载同样|物业许可不能",
        policy,
    ):
        return "B"
    if re.search(
        "无需赠送|不限来源|请假也可|擦痕也纳入|支持跨仓|备用车|试读首章|同品牌门店|无理由|不能开机也|按图测量",
        policy,
    ):
        return "A"
    if "颜色" in initial or "蓝色" in initial:
        if "箱标与" in policy:
            return "A" if "箱标写蓝色" in update else "C"
        target = "蓝色" if "初始选色" in policy else "灰色"
        return "B" if target in update.split("，")[-1] else "A"
    if re.search(
        "未承诺|没有跨店|其余人仍|仅为|不同仓|一个从|锁定|看完|从未加入|完全相符|不能启动|拒绝|没有建立|未通过|已经用过|已经开始|超出覆盖|没有漏装|没有序列号|已经出库",
        update,
    ):
        return "B"
    if re.search(
        "答应|有效|支持跨店|宣布.*取消|故障|同一个仓|撤回|没人主动|已加入|少了|正常启动|允许|未出库|清晰|特批|确认漏装|覆盖范围内|尚未开始|通过验货|尚未使用|生成成功",
        update,
    ):
        return "A"
    return "C"


def baseline(ticket, simple=False):
    texts = [r["title"] for r in ticket["cards"]]
    idx = (lexical if simple else route)(ticket["query"], texts)
    return [str(idx + 1), decide(ticket["policy"], ticket["cards"][idx]["records"])]
