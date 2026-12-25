"""The same game in JAX, to play many thousands of matches at once on a GPU.

It is written separately from the Rust engine, so that each can check the other. The methods have
the names that OpenSpiel's JAX games use. Each one works on a single match and can be compiled
and batched:

    game = Trix()
    step = jax.jit(jax.vmap(game.apply_action))
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from trix.rules import CONTRACTS, PHASES, Rules

DEAL, CHOOSE, REDEAL, DOUBLE, TRICKS, LAYOUT, OVER = range(len(PHASES))
KING, QUEENS, DIAMONDS, LTOOSH, TRIX = range(len(CONTRACTS))

# Moves 0 to 51 play or lay that card. The others are:
PASS = 52
FIRST_CONTRACT = 53
FIRST_DOUBLE = 58
NEW_CARDS = 63

# The player to move while cards are dealt, and at the end.
DEALER = -1
NOBODY = -4

SEATS = np.arange(4)
CARDS = np.arange(52)
SUITS = CARDS % 4
RANKS = CARDS // 4
DIAMOND, HEART = 1, 2
JACK = 9
SEVEN_OF_HEARTS = 22
DEALS = 20
TRIX_POINTS = np.array([200, 150, 100, 50])

# The cards that can be doubled, in the order of their moves: K♥ and the four queens.
CAN_DOUBLE = np.array([46, 40, 41, 42, 43])
ASKED_ABOUT = {KING: CAN_DOUBLE == 46, QUEENS: CAN_DOUBLE != 46}

# Every group of players that does not include all four.
GROUPS = np.array([[group >> seat & 1 for seat in SEATS] for group in range(1, 15)], bool)


class State(NamedTuple):
    """A match at one moment, with every card visible. -1 stands for nobody or nothing."""

    phase: jax.Array  # its number in PHASES
    current_player: jax.Array
    is_terminal: jax.Array
    deal: jax.Array  # how many deals are finished
    redeals: jax.Array  # how often the current deal has been thrown in
    owner: jax.Array
    used: jax.Array  # bool[5]: the contracts already played in this kingdom
    scores: jax.Array  # [4]: points from finished deals

    contract: jax.Array  # its number in CONTRACTS
    points: jax.Array  # [4]: points from the current deal
    dealt: jax.Array  # [52]: who was dealt each card
    holder: jax.Array  # [52]: who holds each card now
    undecided: jax.Array  # bool[5]: the holder of this card may still double it
    doubled: jax.Array  # bool[5]
    excluded: jax.Array  # bool[4, 52]: cards everyone knows a seat does not hold
    won_by: jax.Array  # [52]: who won each card in a trick
    play: jax.Array  # [52]: the cards in the order they were played
    play_seat: jax.Array  # [52]: who played them
    n_played: jax.Array


def _update(s: State, **changes) -> State:
    """The state with these fields changed. Their shapes and types stay as they were."""

    def like(old, new):
        return jnp.broadcast_to(jnp.asarray(new, old.dtype), old.shape)

    return s._replace(**{name: like(getattr(s, name), new) for name, new in changes.items()})


def _select(condition, yes: State, no: State) -> State:
    return jax.tree.map(lambda a, b: jnp.where(condition, a, b), yes, no)


def _hand_sizes(s: State) -> jax.Array:
    return (s.holder == SEATS[:, None]).sum(axis=1)


def _fits(s: State) -> jax.Array:
    """The cards that would fit on the Trix table: jacks, and neighbours of a card on it."""
    table = (s.holder < 0).reshape(13, 4)
    empty = jnp.zeros((1, 4), bool)
    above = jnp.concatenate([table[1:], empty])
    below = jnp.concatenate([empty, table[:-1]])
    return (~table & (above | below)).reshape(52) | (RANKS == JACK) & (s.holder >= 0)


def _asked(s: State) -> jax.Array:
    """Which card its holder may double now. The owner is asked first, then around the table."""
    turn = (s.holder[CAN_DOUBLE].astype(jnp.int32) - s.owner) % 4
    return jnp.where(s.undecided, turn * 5 + np.arange(5), 99).argmin()


def shuffle(key: jax.Array) -> jax.Array:
    """A random deal for `Trix.deal`."""
    return jax.random.permutation(key, SEATS.repeat(13)).astype(jnp.int8)


class Trix:
    """The game under one set of house rules."""

    num_players = 4
    num_actions = 64
    max_chance_outcomes = 52

    def __init__(self, rules: Rules = Rules()):
        self.rules = rules
        diamond, self._trick_cost = (15, 10) if rules.swapped_points else (10, 15)
        # What each card costs the player who wins it, in each contract.
        self._card_cost = np.zeros((5, 52), np.int32)
        self._card_cost[KING, 46] = 75
        self._card_cost[QUEENS, 40:44] = 25
        self._card_cost[DIAMONDS, SUITS == DIAMOND] = diamond

    def new_initial_state(self) -> State:
        """A new match, waiting for its first cards."""
        nobody = jnp.full(52, -1, jnp.int8)
        return State(
            phase=jnp.int8(DEAL),
            current_player=jnp.int32(DEALER),
            is_terminal=jnp.bool_(False),
            deal=jnp.int8(0),
            redeals=jnp.int32(0),
            owner=jnp.int8(0),
            used=jnp.zeros(5, bool),
            scores=jnp.zeros(4, jnp.int32),
            contract=jnp.int8(-1),
            points=jnp.zeros(4, jnp.int32),
            dealt=nobody,
            holder=nobody,
            undecided=jnp.zeros(5, bool),
            doubled=jnp.zeros(5, bool),
            excluded=jnp.zeros((4, 52), bool),
            won_by=nobody,
            play=nobody,
            play_seat=nobody,
            n_played=jnp.int8(0),
        )

    # What the game is waiting for

    def current_player(self, s: State) -> jax.Array:
        return s.current_player

    def is_terminal(self, s: State) -> jax.Array:
        return s.is_terminal

    def is_chance_node(self, s: State) -> jax.Array:
        return s.phase == DEAL

    def chance_outcomes(self, s: State) -> jax.Array:
        """While cards are dealt one by one, how likely each card is to come next."""
        left = s.holder < 0
        return left / jnp.maximum(left.sum(), 1).astype(jnp.float32)

    def returns(self, s: State) -> jax.Array:
        """The final scores, or zeros before the end."""
        return jnp.where(s.is_terminal, s.scores, 0).astype(jnp.float32)

    def legal_actions_mask(self, s: State) -> jax.Array:
        """bool[64]. All false while cards are dealt and at the end."""
        mine = s.holder == s.current_player
        layable = (s.phase == LAYOUT) & mine & _fits(s)
        cards = jnp.where(s.phase == TRICKS, self._playable(s, mine), layable)
        asking = (s.phase == REDEAL) | (s.phase == DOUBLE)
        stuck = (s.phase == LAYOUT) & ~layable.any()
        contracts = ~s.used
        if self.rules.contract_order is not None:
            order = np.array([CONTRACTS.index(name) for name in self.rules.contract_order])
            contracts = np.arange(5) == jnp.asarray(order)[s.used.sum()]
        doubles = np.arange(5) == _asked(s)
        return jnp.concatenate(
            [
                cards,
                (asking | stuck)[None],
                (s.phase == CHOOSE) & contracts,
                (s.phase == DOUBLE) & doubles,
                (s.phase == REDEAL)[None],
            ]
        )

    def _playable(self, s: State, mine: jax.Array) -> jax.Array:
        """The cards that may be played to the current trick."""
        lead = throw = mine
        if not self.rules.free_heart_leads:
            others = mine & (SUITS != HEART)
            lead = jnp.where((s.contract == KING) & others.any(), others, mine)
        if self.rules.forced_discard:
            costly = mine & (jnp.asarray(self._card_cost)[s.contract] > 0)
            throw = jnp.where(costly.any(), costly, mine)
        place = s.n_played % 4
        follow = mine & (SUITS == s.play[s.n_played - place] % 4)
        return jnp.where(place == 0, lead, jnp.where(follow.any(), follow, throw))

    # Moves

    def deal(self, s: State, holder: jax.Array) -> State:
        """Deals a whole deck at once: card `c` goes to seat `holder[c]`."""
        opening = (s.deal == 0) & (s.redeals == 0)
        owner = jnp.where(opening, holder[SEVEN_OF_HEARTS], s.owner)
        shown = opening & (CARDS == SEVEN_OF_HEARTS)
        return _update(
            s,
            phase=CHOOSE,
            current_player=owner,
            owner=owner,
            contract=-1,
            points=0,
            dealt=holder,
            holder=holder,
            undecided=False,
            doubled=False,
            excluded=shown & (SEATS[:, None] != owner),
            won_by=-1,
            play=-1,
            play_seat=-1,
            n_played=0,
        )

    def apply_action(self, s: State, action: jax.Array) -> State:
        """Plays a legal move, or deals this card to the next seat. Illegal moves are not noticed."""
        steps = [
            self._deal_card,
            self._choose,
            self._answer_redeal,
            self._answer_double,
            self._play_card,
            self._lay_or_pass,
            lambda s, action: s,
        ]
        return jax.lax.switch(s.phase, steps, s, action)

    def _deal_card(self, s: State, card: jax.Array) -> State:
        n_dealt = (s.holder >= 0).sum()
        holder = jnp.where(CARDS == card, n_dealt % 4, s.holder)
        return _select(n_dealt == 51, self.deal(s, holder), _update(s, holder=holder))

    def _choose(self, s: State, action: jax.Array) -> State:
        contract = action - FIRST_CONTRACT
        undecided = jnp.zeros(5, bool)
        if self.rules.doubling:
            for number, cards in ASKED_ABOUT.items():
                undecided |= (contract == number) & cards
        s = _update(s, contract=contract, undecided=undecided)

        # All four 2s, or three of them and the 3 of the fourth suit.
        twos, threes = (s.holder[ranks] == SEATS[:, None] for ranks in (RANKS == 0, RANKS == 1))
        terrible = (twos.sum(axis=1) >= 3) & (twos | threes).all(axis=1)
        ask = self.rules.redeal & (contract == TRIX) & terrible.any()
        asking = _update(s, phase=REDEAL, current_player=terrible.argmax())
        return _select(ask, asking, self._ask_or_start(s))

    def _ask_or_start(self, s: State) -> State:
        """Asks the next player who may double a card. When there is none, the owner starts."""
        more = s.undecided.any()
        start = jnp.where(s.contract == TRIX, LAYOUT, TRICKS)
        holder = s.holder[jnp.asarray(CAN_DOUBLE)[_asked(s)]]
        return _update(
            s,
            phase=jnp.where(more, DOUBLE, start),
            current_player=jnp.where(more, holder, s.owner),
        )

    def _answer_redeal(self, s: State, action: jax.Array) -> State:
        thrown_in = _update(
            s,
            phase=DEAL,
            current_player=DEALER,
            redeals=s.redeals + 1,
            contract=-1,
            holder=-1,
        )
        return _select(action == NEW_CARDS, thrown_in, self._ask_or_start(s))

    def _answer_double(self, s: State, action: jax.Array) -> State:
        yes = action != PASS
        this = np.arange(5) == _asked(s)
        shown = yes & (CARDS == jnp.asarray(CAN_DOUBLE)[_asked(s)])
        return self._ask_or_start(
            _update(
                s,
                undecided=s.undecided & ~this,
                doubled=s.doubled | yes & this,
                excluded=s.excluded | shown & (SEATS[:, None] != s.current_player),
            )
        )

    def _play_card(self, s: State, card: jax.Array) -> State:
        player = s.current_player
        place = s.n_played % 4
        led = jnp.where(place == 0, card, s.play[s.n_played - place]) % 4
        costs = jnp.asarray(self._card_cost)[s.contract]

        # What everyone learns: whoever does not follow has none of the suit led, and whoever
        # leads a heart in King of Hearts has nothing else.
        discard = card % 4 != led
        lacks = discard & (SUITS == led)
        if self.rules.forced_discard:
            lacks |= discard & (costs[card] == 0) & (costs > 0)
        if not self.rules.free_heart_leads:
            only_hearts = (s.contract == KING) & (place == 0) & (led == HEART)
            lacks |= only_hearts & (SUITS != HEART)

        s = self._put_down(s, card, lacks)
        going_on = _update(s, current_player=(player + 1) % 4)
        return _select(place == 3, self._finish_trick(s, led, costs), going_on)

    def _put_down(self, s: State, card: jax.Array, lacks: jax.Array) -> State:
        """Moves a card from the hand of the player to move to the table."""
        now = CARDS == s.n_played
        return _update(
            s,
            holder=jnp.where(CARDS == card, -1, s.holder),
            play=jnp.where(now, card, s.play),
            play_seat=jnp.where(now, s.current_player, s.play_seat),
            n_played=s.n_played + 1,
            excluded=s.excluded | lacks & (SEATS[:, None] == s.current_player),
        )

    def _finish_trick(self, s: State, led: jax.Array, costs: jax.Array) -> State:
        spots = s.n_played - 4 + np.arange(4)
        cards, players = s.play[spots], s.play_seat[spots]
        winner = players[jnp.where(cards % 4 == led, cards, -1).argmax()]
        won = (CARDS[:, None] == cards).any(axis=1)

        # A doubled card costs its winner twice as much. The difference goes to the player who
        # held it, or, if that is the winner, to the one who led the trick.
        doubled = (s.doubled[:, None] & (CAN_DOUBLE[:, None] == cards)).any(axis=0)
        if not self.rules.own_double_pays_leader:
            doubled &= players != winner
        profits = jnp.where(players == winner, players[0], players)
        lost = (costs[cards] * (1 + doubled)).sum()
        lost += jnp.where(s.contract == LTOOSH, self._trick_cost, 0)
        gained = (costs[cards] * doubled * (SEATS[:, None] == profits)).sum(axis=1)

        s = _update(
            s,
            points=s.points + gained - lost * (SEATS == winner),
            won_by=jnp.where(won, winner, s.won_by),
            current_player=winner,
        )
        done = s.n_played == 52
        if self.rules.stop_early:
            left = (costs > 0) & (s.holder >= 0)
            done |= (costs > 0).any() & ~left.any()
        return _select(done, self._finish_deal(s), s)

    def _lay_or_pass(self, s: State, action: jax.Array) -> State:
        player = s.current_player
        s = _select(
            action == PASS,
            _update(s, excluded=s.excluded | _fits(s) & (SEATS[:, None] == player)),
            self._put_down(s, action, jnp.zeros(52, bool)),
        )
        # In Trix, only players who are out have points.
        sizes = _hand_sizes(s)
        out = (SEATS == player) & (sizes == 0)
        points = jnp.where(out, jnp.asarray(TRIX_POINTS)[(s.points > 0).sum()], s.points)
        done = (points > 0).sum() == 3
        points = jnp.where(done & (points == 0), TRIX_POINTS[3], points)

        after = (player + 1 + SEATS) % 4
        s = _update(s, points=points, current_player=after[(sizes[after] > 0).argmax()])
        return _select(done, self._finish_deal(s), s)

    def _finish_deal(self, s: State) -> State:
        deal = s.deal + 1
        over = deal == DEALS
        kingdom_done = (deal % 5 == 0) & ~over
        return _update(
            s,
            phase=jnp.where(over, OVER, DEAL),
            current_player=jnp.where(over, NOBODY, DEALER),
            is_terminal=over,
            deal=deal,
            redeals=0,
            owner=(s.owner + kingdom_done) % 4,
            used=(s.used | (np.arange(5) == s.contract)) & ~kingdom_done,
            scores=s.scores + s.points,
            holder=-1,
        )

    # What a player may know

    def view(self, s: State, seat: jax.Array) -> dict[str, jax.Array]:
        """Everything one player may know, and nothing else, as `trix.View` has it.

        Only `current_player` says whose turn it really is.
        """
        secret = ((s.phase == REDEAL) | (s.phase == DOUBLE)) & (s.current_player != seat)
        start = jnp.where(s.contract == TRIX, LAYOUT, TRICKS)
        asked = (s.phase == DOUBLE) & ~secret
        return {
            "seat": jnp.asarray(seat, jnp.int8),
            "phase": jnp.where(secret, start, s.phase).astype(jnp.int8),
            "to_move": jnp.where(secret, s.owner, s.current_player).astype(jnp.int8),
            "asked": jnp.where(asked, jnp.asarray(CAN_DOUBLE)[_asked(s)], -1).astype(jnp.int8),
            "deal": s.deal,
            "redeals": s.redeals,
            "owner": s.owner,
            "used": s.used,
            "contract": s.contract,
            "scores": s.scores,
            "points": s.points,
            "hand": s.holder == seat,
            "hand_sizes": _hand_sizes(s).astype(jnp.int8),
            "play": s.play,
            "play_seat": s.play_seat,
            "n_played": s.n_played,
            "won_by": s.won_by,
            "doubled_by": jnp.where(s.doubled, s.dealt[CAN_DOUBLE], -1).astype(jnp.int8),
            "excluded": s.excluded & (s.phase != DEAL),
            "could_hold": self.could_hold(s, seat),
        }

    def could_hold(self, s: State, seat: jax.Array) -> jax.Array:
        """bool[4, 52]: the cards each player could hold, as far as `seat` can tell. Exact.

        While cards are dealt one by one, nobody knows anything about the others' cards.
        """
        dealing = s.phase == DEAL
        hidden = (dealing | (s.holder >= 0)) & (s.holder != seat)
        possible = hidden & (dealing | ~s.excluded) & (SEATS[:, None] != seat)

        # When some cards can only be in the hands of a group, and there are just enough of them
        # to fill those hands, then the players in the group hold nothing else.
        outside = (possible & ~GROUPS[:, :, None]).any(axis=1)
        only_here = hidden & ~outside
        room = (GROUPS * _hand_sizes(s)).sum(axis=1)
        full = (only_here.sum(axis=1) == room) & ~jnp.asarray(GROUPS)[:, seat]
        ruled_out = (full[:, None] & GROUPS)[:, :, None] & ~only_here[:, None, :]
        return possible & ~ruled_out.any(axis=0) | (SEATS[:, None] == seat) & (s.holder == seat)
