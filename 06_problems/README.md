# 06_problems

## GRAVEYARD.md
Everything that failed, logged as it happened between 4 and 14 December, with the leaderboard
evidence that killed it. Written for my own use during the competition, so it is terse and
unedited. It is the most useful file here if you are trying the same things.

## PAST_SUBMISSIONS_LESSONS.md
Predicted gain against realised gain for each submission, with the transfer factor. Includes the
5 December discovery that the "leak-free" validation library was never filtering, which invalidated
every measurement taken before it.

## Open problems
Stated at the end of each section of `../05_observations/OBSERVATIONS.md`:

1. Is the hard-negative gain real discrimination or decoy detection? (shuffled-spectrum control, unrun)
2. Can an unrepresentative feedback slice be detected before committing to it?
3. Is the coverage gap in the generator or in the DreaMS neighbourhoods under instrument shift?
4. When the truth is not recovered, did the rule set never generate it, or did the scorer not recognise it?
