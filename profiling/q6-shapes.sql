SELECT gridX, gridY, gridZ, blockX, blockY, blockZ, count(*) AS launches,
       round(avg(end-start)/1e6,4) AS mean_ms,
       round(sum(end-start)/1e6,2) AS total_ms
FROM CUPTI_ACTIVITY_KIND_KERNEL
WHERE demangledName IN (SELECT id FROM StringIds WHERE value LIKE '%mul_mat_vec_q<%ggml_type)14,%')
GROUP BY gridX, gridY, gridZ, blockX, blockY, blockZ
ORDER BY sum(end-start) DESC;
