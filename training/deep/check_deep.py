"""Replay rounds from the C++ engine in the Python engine: same legal moves, same net scores, same results.

    training/deep/build/eval --dump 300 fable | python -m training.deep.check_deep public/model/yaniv-net-contest-fable.json
"""
import json
import sys
from pathlib import Path

from training.yaniv.engine import State, apply_action, legal_actions, make_view, rank_of, resolve_showdown
from training.yaniv.features import net_actions, score_actions
from training.yaniv.network import load_net


def act_id(action) -> int:
    if action.kind == "yaniv":
        return 112
    cards = [c for c in range(54) if action.discard_mask >> c & 1]
    return (rank_of(cards[0]) * 4 + len(cards) - 1) * 2 + (action.draw == "open")


def rebuild(g) -> State:
    left = {r: [r + 13 * s for s in range(4)] if r < 13 else [52, 53] for r in range(14)}
    hands = [sum(1 << left[r].pop() for r in hand) for hand in g["hands"]]
    return State(hands=hands, known=[0, 0], stock=[left[r].pop() for r in g["stock"]], discard=[left[g["open"]].pop()],
                 scores=list(g["scores"]), turn=g["leader"], ply=0)


def pick(state, view, wanted, actions):
    """The Python move for an id: of the same rank, cards the opponent knows go first."""
    fits = [a for a in actions if act_id(a) == wanted]
    return max(fits, key=lambda a: (a.discard_mask & view.my_known).bit_count())


def main() -> None:
    net = load_net(Path(sys.argv[1]))
    rounds = moves = 0
    worst = 0.0
    for line in sys.stdin:
        g = json.loads(line)
        s = rebuild(g)
        for m in g["moves"]:
            view = make_view(s, s.turn)
            actions = legal_actions(view)
            unique, _ = net_actions(actions)
            theirs = dict(zip(m["legal"], m["score"]))
            mine = dict(zip(map(act_id, unique), map(float, score_actions(net, view, unique))))
            assert set(mine) == set(theirs), (mine, theirs)
            worst = max([worst] + [abs(mine[a] - theirs[a]) / max(1.0, abs(mine[a])) for a in mine])
            apply_action(s, pick(s, view, m["act"], actions))
            moves += 1
        if not s.terminal:
            resolve_showdown(s)
        assert s.scores == g["end"] and s.result.added == g["added"], (s.scores, g["end"])
        rounds += 1
    assert worst < 1e-2, worst
    print(f"ok: {rounds} rounds, {moves} moves, largest relative score difference {worst:.1e}")


if __name__ == "__main__":
    main()
