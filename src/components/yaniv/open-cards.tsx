"use client";

import { Layers } from "lucide-react";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { PlayingCard } from "@/components/yaniv/playing-card";
import { type State, cardsFromMask, maskPoints, sortHand } from "@/lib/yaniv/engine";

/** The stock in the order it will be drawn: the next card first. */
export function drawOrder(state: State): number[] {
  return state.stock.slice().reverse();
}

/** Beside the piles while the cards are open: the way to the whole deck. */
export function DeckOrderButton({ left, onClick }: { left: number; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={`See all ${left} cards left in the deck, in order`}
      className="flex min-h-11 flex-col items-center gap-1 self-center rounded-xl border border-[#8fd3ff]/50 bg-black/25 px-3 py-2 text-xs leading-tight text-[#f6edd9] transition hover:bg-black/40 focus-visible:ring-2 focus-visible:ring-white focus-visible:outline-none"
    >
      <Layers aria-hidden="true" className="size-5 text-[#8fd3ff]" />
      <span>All {left}</span>
    </button>
  );
}

/** Everything on the table that is normally hidden, and what the net is told when it picks a move. */
export function OpenCardsWindow({
  state,
  onTable,
  onTableChange,
  open,
  onOpenChange,
}: {
  state: State;
  /** The cards also lie face up on the table behind this window. */
  onTable: boolean;
  onTableChange: (onTable: boolean) => void;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const deck = drawOrder(state);
  const netHand = sortHand(cardsFromMask(state.hands[1]));
  const netPoints = maskPoints(state.hands[1]);
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[calc(var(--app-h,100dvh)*0.92)] gap-4 overflow-y-auto border border-[#8fd3ff]/30 bg-[#1a140f] text-[#f6edd9] shadow-2xl sm:max-w-3xl">
        <DialogHeader className="pr-10">
          <DialogTitle className="font-display text-2xl text-[#f6edd9]">Every hidden card</DialogTitle>
          <DialogDescription className="text-[#f6edd9]/75">
            The deck was shuffled once, before the deal. Every draw takes the first card in this list.
          </DialogDescription>
        </DialogHeader>
        <button
          type="button"
          role="switch"
          aria-checked={onTable}
          onClick={() => onTableChange(!onTable)}
          className="flex min-h-11 w-full items-center justify-between gap-3 rounded-xl border border-white/10 bg-white/5 px-3 text-left text-sm hover:bg-white/10 focus-visible:ring-2 focus-visible:ring-white focus-visible:outline-none"
        >
          Keep these cards face up on the table
          <span
            aria-hidden="true"
            className={"relative h-6 w-10 shrink-0 rounded-full transition " + (onTable ? "bg-[#8fd3ff]" : "bg-white/20")}
          >
            <span className={"absolute top-1 left-1 size-4 rounded-full bg-[#fbf7ef] shadow transition " + (onTable ? "translate-x-4" : "")} />
          </span>
        </button>
        <div className="space-y-5">
          <section>
            <h3 className="text-sm font-semibold text-[#8fd3ff]">
              The net holds {netPoints} {netPoints === 1 ? "point" : "points"}
            </h3>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {netHand.map((card) => (
                <PlayingCard key={card} card={card} size="sm" />
              ))}
            </div>
          </section>
          <section>
            <h3 className="text-sm font-semibold text-[#8fd3ff]">
              {deck.length ? `Deck, ${deck.length} left, next card first` : "The deck is empty"}
            </h3>
            <ol className="mt-2 grid grid-cols-[repeat(auto-fill,2.75rem)] justify-between gap-x-1.5 gap-y-2.5">
              {deck.map((card, index) => (
                <li key={card} className="flex flex-col items-center gap-1">
                  <PlayingCard card={card} size="sm" className={index === 0 ? "ring-2 ring-[#8fd3ff]" : ""} />
                  <span className={"text-xs " + (index === 0 ? "font-semibold text-[#8fd3ff]" : "text-[#f6edd9]/60")}>
                    {index === 0 ? "next" : index + 1}
                  </span>
                </li>
              ))}
            </ol>
          </section>
          <section className="grid gap-4 border-t border-white/10 pt-4 text-sm leading-relaxed tab:grid-cols-2">
            <div>
              <h3 className="font-semibold text-[#8fd3ff]">What the net is told</h3>
              <p className="mt-1 text-[#f6edd9]/85">
                Its own hand, the open card and everything thrown, both scores, how many cards you hold, and whether you drew
                from the deck or took the open card. An open card you took stays known to it until you throw it.
              </p>
            </div>
            <div>
              <h3 className="font-semibold text-[#8fd3ff]">What it is never told</h3>
              <p className="mt-1 text-[#f6edd9]/85">
                Your hidden cards and the order of the deck. When it looks ahead, it makes up hands and decks from the cards
                it has not seen. Turning this view on or off changes nothing for the net.
              </p>
            </div>
          </section>
        </div>
      </DialogContent>
    </Dialog>
  );
}
