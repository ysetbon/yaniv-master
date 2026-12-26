"use client";

import { Layers } from "lucide-react";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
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
export function OpenCardsSheet({
  state,
  open,
  onOpenChange,
}: {
  state: State;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const deck = drawOrder(state);
  const netHand = sortHand(cardsFromMask(state.hands[1]));
  const netPoints = maskPoints(state.hands[1]);
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent
        side="bottom"
        className="mx-auto max-h-[calc(var(--app-h,100dvh)*0.9)] max-w-3xl gap-0 overflow-y-auto rounded-t-2xl border border-[#8fd3ff]/25 bg-[#1a140f] pb-[max(env(safe-area-inset-bottom),1.5rem)] text-[#f6edd9]"
      >
        <SheetHeader className="pr-12">
          <SheetTitle className="font-display text-2xl text-[#f6edd9]">Every hidden card</SheetTitle>
          <SheetDescription className="text-[#f6edd9]/75">
            The deck was shuffled once, before the deal. Every draw takes the first card in this list.
          </SheetDescription>
        </SheetHeader>
        <div className="space-y-5 px-4">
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
                Your hidden cards and the order of the deck. Turning this view on or off changes nothing for the net.
              </p>
            </div>
          </section>
        </div>
      </SheetContent>
    </Sheet>
  );
}
