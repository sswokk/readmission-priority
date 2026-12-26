-- The model and the history rule each get exactly K slots.
-- break_tie is a random permutation generated before inspecting outcomes.
-- The outcome and patient identifier never enter either ORDER BY clause.
SELECT seq,
       ROW_NUMBER() OVER (ORDER BY risk DESC, break_tie ASC) AS model_rank,
       ROW_NUMBER() OVER (ORDER BY prior_stays DESC, break_tie ASC) AS history_rank
FROM scored_stays
ORDER BY seq
