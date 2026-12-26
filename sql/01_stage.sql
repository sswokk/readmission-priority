-- Only the columns used by this study. The table lives for one session.
CREATE TEMPORARY TABLE encounters (
    encounter_id BIGINT PRIMARY KEY,
    patient_nbr BIGINT NOT NULL,
    age VARCHAR(12) NOT NULL,
    admission_type_id INTEGER NOT NULL,
    discharge_disposition_id INTEGER NOT NULL,
    time_in_hospital INTEGER NOT NULL,
    num_lab_procedures INTEGER NOT NULL,
    num_procedures INTEGER NOT NULL,
    num_medications INTEGER NOT NULL,
    number_outpatient INTEGER NOT NULL,
    number_emergency INTEGER NOT NULL,
    number_inpatient INTEGER NOT NULL,
    number_diagnoses INTEGER NOT NULL,
    A1Cresult VARCHAR(12) NOT NULL,
    insulin VARCHAR(12) NOT NULL,
    diabetesMed VARCHAR(5) NOT NULL,
    readmitted VARCHAR(5) NOT NULL
);
