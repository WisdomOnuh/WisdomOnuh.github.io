-- Hospital lab records: isolate one test and check for duplicates (MySQL)
-- The patient ID column has been renamed and no patient data is included.

-- 1. How many lab order records are there?
SELECT COUNT(*) FROM lab_orders_full;

-- 2. Pull every B-HCG result.
SELECT *
FROM lab_orders_full
WHERE parameter_name LIKE '%B-HCG%';

-- 3. Check the structure of the combined dataset.
DESCRIBE final_dataset;

-- 4. Find results entered more than once.
--    A duplicate is a record that matches on all 13 fields.
SELECT
    patient_id, gender, date_of_birth, INVESTIGATION, Parameter_name,
    Result_value, normality, Normal_range,
    Order_Date, Order_Time, Complete_Date, Complete_Time, Order_Doctor,
    COUNT(*) AS duplicate_count
FROM final_dataset
GROUP BY
    patient_id, gender, date_of_birth, INVESTIGATION, Parameter_name,
    Result_value, normality, Normal_range,
    Order_Date, Order_Time, Complete_Date, Complete_Time, Order_Doctor
HAVING COUNT(*) > 1;
