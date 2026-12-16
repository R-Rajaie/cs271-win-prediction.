"""Per-minute game-state features from a Match-V5 timeline.

state_at(timeline, t) uses the frame for minute t and only events with
timestamp <= t * 60000 ms, so nothing after minute t can leak in.
Every feature is blue (participants 1-5) minus red (6-10).
"""

FEATURES = [
    "gold", "xp", "level", "lane_cs", "jungle_cs",
    "kills", "first_blood",
    "towers", "inhibitors", "plates", "first_tower",
    "dragons", "elders", "grubs", "heralds", "barons", "atakhan", "soul",
    "wards_placed", "wards_killed",
]

def side(pid):
    """+1 for a blue participant, -1 for red, 0 for minions/towers."""
    return 1 if 1 <= pid <= 5 else (-1 if 6 <= pid <= 10 else 0)

def team_sign(team_id):
    return 1 if team_id == 100 else (-1 if team_id == 200 else 0)

def state_at(timeline, t):
    frames = timeline["info"]["frames"]
    cutoff = t * 60000
    f = dict.fromkeys(FEATURES, 0)
    for pid_s, pf in frames[t]["participantFrames"].items():
        s = side(int(pid_s))
        f["gold"] += s * pf["totalGold"]
        f["xp"] += s * pf["xp"]
        f["level"] += s * pf["level"]
        f["lane_cs"] += s * pf["minionsKilled"]
        f["jungle_cs"] += s * pf["jungleMinionsKilled"]
    dragons = {1: 0, -1: 0}
    for fr in frames[: t + 1]:
        for e in fr["events"]:
            if e["timestamp"] > cutoff:
                continue
            typ = e["type"]
            if typ == "CHAMPION_KILL":
                s = -side(e.get("victimId", 0))          # credit the team that did not die
                f["kills"] += s
                if f["first_blood"] == 0:
                    f["first_blood"] = s
            elif typ == "BUILDING_KILL":
                s = -team_sign(e.get("teamId"))          # teamId = team that lost the building
                if e.get("buildingType") == "TOWER_BUILDING":
                    f["towers"] += s
                    if f["first_tower"] == 0:
                        f["first_tower"] = s
                elif e.get("buildingType") == "INHIBITOR_BUILDING":
                    f["inhibitors"] += s
            elif typ == "TURRET_PLATE_DESTROYED":
                f["plates"] += -team_sign(e.get("teamId"))
            elif typ == "ELITE_MONSTER_KILL":
                s = team_sign(e.get("killerTeamId"))
                mt = e.get("monsterType")
                if mt == "DRAGON":
                    if e.get("monsterSubType") == "ELDER_DRAGON":
                        f["elders"] += s
                    else:
                        f["dragons"] += s
                        if s:
                            dragons[s] += 1
                elif mt == "HORDE":
                    f["grubs"] += s
                elif mt == "RIFTHERALD":
                    f["heralds"] += s
                elif mt == "BARON_NASHOR":
                    f["barons"] += s
                elif mt == "ATAKHAN":
                    f["atakhan"] += s
            elif typ == "DRAGON_SOUL_GIVEN":
                s = team_sign(e.get("teamId"))
                if s == 0:                               # the API sometimes reports teamId 0
                    s = 1 if dragons[1] >= 4 else (-1 if dragons[-1] >= 4 else 0)
                f["soul"] = s
            elif typ == "WARD_PLACED":
                if e.get("wardType") != "UNDEFINED":
                    f["wards_placed"] += side(e.get("creatorId", 0))
            elif typ == "WARD_KILL":
                f["wards_killed"] += side(e.get("killerId", 0))
    return [f[k] for k in FEATURES]
