-- Cross-check the binary target against all three original labels.
SELECT readmitted, COUNT(*) AS stays
FROM encounters
WHERE discharge_disposition_id NOT IN (11, 13, 14, 19, 20, 21)
GROUP BY readmitted
ORDER BY readmitted;
