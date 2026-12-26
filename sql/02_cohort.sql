-- Prediction point: discharge. Use patient_nbr ONLY for grouping.
-- See IDS_mapping.csv for UCI's discharge codes.
SELECT encounter_id, patient_nbr, age AS age_band,
       admission_type_id AS admission_type,
       discharge_disposition_id AS discharge_code,
       time_in_hospital, num_lab_procedures, num_procedures, num_medications,
       number_outpatient, number_emergency, number_inpatient, number_diagnoses,
       A1Cresult AS a1c, insulin, diabetesMed AS diabetes_med,
       CASE WHEN readmitted = '<30' THEN 1 ELSE 0 END AS early_return
FROM encounters
WHERE discharge_disposition_id NOT IN (11, 13, 14, 19, 20, 21)
ORDER BY encounter_id;
