-- Customer Segmentation - base SQL queries
-- Clustering itself runs in Python (scikit-learn); these queries support EDA.

-- 1. Monetary distribution by country
SELECT country,
       COUNT(*) AS customers,
       ROUND(AVG(monetary), 2) AS avg_monetary,
       ROUND(AVG(frequency), 2) AS avg_frequency,
       ROUND(AVG(recency_days), 1) AS avg_recency
FROM customers
GROUP BY country
ORDER BY avg_monetary DESC;

-- 2. Channel preference split
SELECT preferred_channel,
       COUNT(*) AS customers,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM customers), 2) AS pct
FROM customers
GROUP BY preferred_channel
ORDER BY customers DESC;

-- 3. RFM quantile bucketing (approximation of RFM scoring)
WITH rfm AS (
  SELECT customer_id, monetary, frequency, recency_days,
         NTILE(5) OVER (ORDER BY monetary DESC)      AS m_score,
         NTILE(5) OVER (ORDER BY frequency DESC)     AS f_score,
         NTILE(5) OVER (ORDER BY recency_days ASC)   AS r_score
  FROM customers
)
SELECT (6 - r_score) || (6 - f_score) || (6 - m_score) AS rfm_code,
       COUNT(*) AS customers,
       ROUND(AVG(monetary), 2) AS avg_monetary
FROM rfm
GROUP BY rfm_code
ORDER BY rfm_code DESC
LIMIT 15;

-- 4. Tenure vs monetary (are older customers worth more?)
SELECT CASE
         WHEN signup_days_ago < 180  THEN '0-6m'
         WHEN signup_days_ago < 365  THEN '6-12m'
         WHEN signup_days_ago < 730  THEN '1-2y'
         ELSE '2y+'
       END AS tenure_bucket,
       COUNT(*) AS customers,
       ROUND(AVG(monetary), 2) AS avg_monetary
FROM customers
GROUP BY tenure_bucket
ORDER BY avg_monetary DESC;
