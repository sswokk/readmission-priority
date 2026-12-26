-- One row per prior-use band. These are encounters, so a patient can appear
-- in more than one band. Only the development patients enter this query.
WITH history AS (
    SELECT CASE WHEN e.number_inpatient >= 3 THEN 3
                ELSE e.number_inpatient END AS prior_band,
           CASE WHEN e.readmitted = '<30' THEN 1 ELSE 0 END AS flag
    FROM encounters e
    JOIN development d ON d.patient_nbr = e.patient_nbr
    WHERE e.discharge_disposition_id NOT IN (11, 13, 14, 19, 20, 21)
)
SELECT prior_band, COUNT(*) AS stays, SUM(flag) AS early_returns,
       ROUND(100.0 * SUM(flag) / NULLIF(COUNT(*), 0), 2) AS percent_early
FROM history
GROUP BY prior_band
ORDER BY prior_band;
