"""The cinema (plan 29, stage 3): a program beside Fritz that will hand a film
to the people he names, at a link.

It is not a part of the brain. It imports nothing of his, holds none of his
keys and none of Plex's, and can't read his files: the desk app starts it in a
box (cinema_box.rs) with no network and no folder but this one and Python's.
Its only ways in are listening sockets the desk app opens and hands to it:

- **Fritz's** (talk.py), where he says which rooms there are;
- **the page's** (page.py), which this PC alone reaches;
- **its side door** (side_door.py), where people come: whoever has an evening's
  word is let through to it by the web server at the forwarded port, which the
  desk app runs in a box of its own while an evening is on (cinema_door.rs).

What there is to know of an evening is in rooms.py, and of its guests in
guests.py: in memory and nowhere else.
Where its film is, for everybody at once, is in clock.py, and in_step.py
carries it to their pages.
The film is cut by ffmpeg, in the same box: Fritz opens the file and hands it
in (order.py, films.py), each of its lanes is a run of ffmpeg's or several
(cuts.py, film.py, boxes.py), and what a player asks for is in lists.py.
"""
from __future__ import annotations

# What Fritz and the cinema say to each other, by number: they come in the
# same pack, but he outlives an update of it until he is started again.
SPEAKS = 3
