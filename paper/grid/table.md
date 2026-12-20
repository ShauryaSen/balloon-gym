# 2026-12-15

41024 rows from 24564 jobs

### ablation_blind: max_distance
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 158,943 | 155,859 | 149,772 to 167,432 | 6035.123 | 0.72 | 160,395, 160,002, 156,877, 158,077, 159,361 |

### ablation_blind: reach
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 57,663 | 50,397 | 51,511 to 64,184 | 0.344 | 0.76 | 55,181, 53,079, 61,757, 61,966, 56,333 |

### ablation_blind: waypoints
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 83,818 | 67,859 | 73,370 to 95,388 | 0.669 | 0.65 | 86,216, 92,244, 81,245, 74,602, 84,784 |

### ablation_step60: max_distance
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 464,600 | 459,881 | 437,357 to 490,324 | 5970.656 | 0.69 | 456,581, 449,541, 470,701, 476,081, 470,095 |

### ablation_step60: reach
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 181,597 | 158,750 | 162,926 to 201,586 | 0.312 | 0.71 | 183,837, 182,852, 178,033, 176,371, 186,894 |

### ablation_step60: waypoints
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 238,217 | 187,954 | 209,490 to 269,988 | 0.708 | 0.67 | 246,271, 275,966, 245,519, 212,695, 210,635 |

### ablation_view_ahead: max_distance
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 163,574 | 158,900 | 153,789 to 172,870 | 6173.436 | 0.78 | 164,407, 163,901, 162,920, 166,650, 159,993 |

### ablation_view_ahead: reach
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 54,918 | 47,022 | 48,985 to 61,239 | 0.400 | 0.83 | 58,316, 54,045, 55,822, 50,870, 55,536 |

### ablation_view_ahead: waypoints
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 69,811 | 57,686 | 61,154 to 79,095 | 0.738 | 0.79 | 77,534, 61,739, 68,264, 70,971, 70,544 |

### ablation_view_patch: max_distance
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 158,006 | 154,858 | 148,615 to 166,965 | 6059.016 | 0.71 | 157,185, 155,847, 161,680, 156,579, 158,737 |

### ablation_view_patch: reach
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 58,987 | 53,944 | 52,872 to 65,571 | 0.312 | 0.73 | 56,023, 63,312, 56,149, 55,078, 64,372 |

### ablation_view_patch: waypoints
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 88,438 | 70,930 | 76,504 to 101,940 | 0.635 | 0.61 | 81,781, 92,714, 89,139, 88,105, 90,452 |

### control: max_distance
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 101,151 | 83,862 | 78,425 to 125,253 | 3961.684 | 0.00 |  |
| greedy | 32 | 107,489 | 91,340 | 85,237 to 130,252 | 3990.442 | 0.08 |  |
| fixed_plan | 32 | 172,031 | 164,960 | 147,132 to 195,741 | 6616.598 | 0.88 |  |
| mpc_blind | 32 | 179,346 | 171,447 | 154,158 to 203,906 | 6974.329 | 0.97 |  |
| mpc | 32 | 181,655 | 172,697 | 156,720 to 206,420 | 7032.996 | 1.00 |  |
| mpc_truth | 32 | 191,085 | 180,084 | 165,854 to 216,056 | 7368.109 | 1.12 |  |
| hindsight | 32 | 200,143 | 188,219 | 175,456 to 224,247 | 8153.414 | 1.23 |  |
| ppo | 160 | 158,902 | 155,967 | 149,537 to 167,795 | 6074.346 | 0.72 | 158,101, 159,495, 160,142, 158,235, 158,536 |
| ppo_tuned | 160 | 163,589 | 160,229 | 153,753 to 173,147 | 6321.394 | 0.78 | 165,436, 163,592, 165,535, 163,116, 160,264 |

### control: reach
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 89,739 | 88,060 | 74,384 to 106,617 | 0.156 | 0.00 |  |
| greedy | 32 | 101,747 | 103,486 | 85,457 to 119,556 | 0.094 | -0.29 |  |
| fixed_plan | 32 | 64,537 | 64,363 | 51,267 to 79,235 | 0.281 | 0.60 |  |
| mpc_blind | 32 | 45,894 | 37,013 | 34,186 to 59,639 | 0.500 | 1.04 |  |
| mpc | 32 | 47,622 | 39,731 | 36,107 to 60,976 | 0.469 | 1.00 |  |
| mpc_truth | 32 | 34,707 | 27,682 | 26,062 to 45,291 | 0.594 | 1.31 |  |
| hindsight | 32 | 34,115 | 28,033 | 26,094 to 43,301 | 0.656 | 1.32 |  |
| ppo | 160 | 58,522 | 51,918 | 52,428 to 64,900 | 0.300 | 0.74 | 60,880, 57,174, 60,765, 56,552, 57,241 |
| ppo_tuned | 160 | 48,457 | 41,809 | 43,380 to 53,658 | 0.419 | 0.98 | 45,934, 48,235, 50,549, 49,075, 48,489 |

### control: station_keeping
split test

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.030 | 0.026 | 0.025 to 0.036 | 0.030 | 0.00 |  |
| greedy | 32 | 0.069 | 0.030 | 0.032 to 0.114 | 0.069 | 1.50 |  |
| mpc_blind | 32 | 0.041 | 0.029 | 0.028 to 0.057 | 0.041 | 0.41 |  |
| mpc | 32 | 0.056 | 0.030 | 0.029 to 0.091 | 0.056 | 1.00 |  |
| mpc_truth | 32 | 0.108 | 0.033 | 0.045 to 0.185 | 0.108 | 2.97 |  |
| qrdqn | 160 | 0.081 | 0.030 | 0.055 to 0.107 | 0.081 | 1.94 | 0.082, 0.087, 0.075, 0.071, 0.088 |

### control: waypoints
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 148,202 | 147,218 | 120,942 to 177,859 | 0.438 | 0.00 |  |
| greedy | 32 | 168,562 | 155,004 | 131,225 to 210,771 | 0.385 | -0.21 |  |
| fixed_plan | 32 | 106,927 | 87,349 | 76,163 to 144,172 | 0.583 | 0.42 |  |
| mpc_blind | 32 | 54,289 | 44,102 | 41,415 to 69,217 | 0.750 | 0.95 |  |
| mpc | 32 | 49,587 | 40,711 | 37,894 to 63,084 | 0.740 | 1.00 |  |
| mpc_truth | 32 | 38,542 | 29,047 | 29,229 to 50,240 | 0.885 | 1.11 |  |
| hindsight | 32 | 35,270 | 28,866 | 28,126 to 43,664 | 0.938 | 1.15 |  |
| ppo | 160 | 88,964 | 67,219 | 76,419 to 103,057 | 0.673 | 0.60 | 86,704, 82,142, 106,578, 72,006, 97,391 |
| ppo_tuned | 160 | 59,431 | 47,777 | 52,688 to 66,574 | 0.738 | 0.90 | 58,876, 55,214, 62,522, 59,824, 60,720 |

### fleet: max_distance, 4 balloons
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 100,885 | 83,660 | 78,449 to 124,536 | 3923.687 | 0.00 |  |
| greedy | 32 | 102,741 | 85,684 | 83,169 to 124,637 | 3931.634 | 0.02 |  |
| fixed_plan | 32 | 164,838 | 158,018 | 140,469 to 188,275 | 6267.670 | 0.82 |  |
| mpc_blind | 32 | 178,281 | 170,111 | 152,719 to 203,690 | 6886.363 | 0.99 |  |
| mpc | 32 | 178,772 | 170,279 | 153,952 to 202,867 | 6920.733 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 176,999 | 170,195 | 152,395 to 201,012 | 6794.754 | 0.98 |  |
| mpc (own belief, own planning) | 32 | 182,735 | 173,690 | 157,681 to 207,537 | 7078.654 | 1.05 |  |
| mpc (shared belief, own planning) | 32 | 183,884 | 174,515 | 158,421 to 208,833 | 7142.348 | 1.07 |  |
| mpc_truth | 32 | 189,009 | 182,036 | 163,455 to 213,750 | 7260.382 | 1.13 |  |
| hindsight | 32 | 193,482 | 181,329 | 169,283 to 217,675 | 7710.310 | 1.19 |  |
| ppo | 160 | 156,490 | 153,450 | 148,035 to 164,628 | 6045.533 | 0.71 | 156,230, 154,105, 152,707, 156,724, 162,683 |
| ppo_tuned | 160 | 165,821 | 161,794 | 156,282 to 175,010 | 6397.155 | 0.83 | 165,370, 163,883, 164,029, 168,327, 167,495 |

### fleet: reach, 4 balloons
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 91,150 | 88,863 | 76,630 to 107,090 | 0.156 | 0.00 |  |
| greedy | 32 | 91,913 | 93,707 | 80,242 to 104,503 | 0.156 | -0.02 |  |
| fixed_plan | 32 | 67,446 | 64,524 | 57,938 to 77,729 | 0.258 | 0.53 |  |
| mpc_blind | 32 | 48,851 | 44,340 | 38,444 to 60,342 | 0.430 | 0.95 |  |
| mpc | 32 | 46,788 | 40,602 | 36,385 to 58,868 | 0.461 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 47,491 | 42,060 | 37,120 to 59,474 | 0.453 | 0.98 |  |
| mpc (own belief, own planning) | 32 | 45,775 | 40,909 | 35,977 to 56,809 | 0.484 | 1.02 |  |
| mpc (shared belief, own planning) | 32 | 46,083 | 41,470 | 36,003 to 57,772 | 0.461 | 1.02 |  |
| mpc_truth | 32 | 36,655 | 30,051 | 28,175 to 46,787 | 0.578 | 1.23 |  |
| hindsight | 32 | 37,065 | 31,695 | 29,246 to 46,187 | 0.609 | 1.22 |  |
| ppo | 160 | 64,017 | 58,119 | 58,318 to 70,040 | 0.295 | 0.61 | 59,148, 64,142, 62,501, 69,907, 64,389 |
| ppo_tuned | 160 | 49,766 | 44,036 | 44,854 to 54,880 | 0.441 | 0.93 | 50,842, 48,273, 50,365, 49,397, 49,956 |

### fleet: station_keeping, 4 balloons
split test

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.046 | 0.034 | 0.034 to 0.058 | 0.046 | 0.00 |  |
| greedy | 32 | 0.117 | 0.053 | 0.056 to 0.193 | 0.117 | 0.73 |  |
| mpc_blind | 32 | 0.084 | 0.043 | 0.045 to 0.130 | 0.084 | 0.39 |  |
| mpc | 32 | 0.143 | 0.059 | 0.076 to 0.222 | 0.143 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 0.120 | 0.052 | 0.064 to 0.188 | 0.120 | 0.76 |  |
| mpc (own belief, own planning) | 32 | 0.144 | 0.060 | 0.075 to 0.224 | 0.144 | 1.00 |  |
| mpc (shared belief, own planning) | 32 | 0.129 | 0.060 | 0.065 to 0.206 | 0.129 | 0.86 |  |
| mpc_truth | 32 | 0.183 | 0.083 | 0.097 to 0.284 | 0.183 | 1.40 |  |

### fleet: waypoints, 4 balloons
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 82,854 | 74,440 | 63,432 to 104,820 | 0.646 | 0.00 |  |
| greedy | 32 | 67,914 | 48,664 | 48,633 to 90,836 | 0.729 | 0.26 |  |
| fixed_plan | 32 | 56,035 | 44,562 | 41,710 to 72,437 | 0.750 | 0.47 |  |
| mpc_blind | 32 | 26,415 | 20,843 | 21,160 to 32,626 | 0.927 | 1.00 |  |
| mpc | 32 | 26,172 | 19,161 | 20,177 to 33,192 | 0.906 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 24,566 | 19,904 | 19,823 to 30,375 | 0.948 | 1.03 |  |
| mpc (own belief, own planning) | 32 | 29,485 | 23,374 | 23,354 to 36,651 | 0.896 | 0.94 |  |
| mpc (shared belief, own planning) | 32 | 28,521 | 22,017 | 22,411 to 35,515 | 0.906 | 0.96 |  |
| mpc_truth | 32 | 20,904 | 18,410 | 17,791 to 24,625 | 0.990 | 1.09 |  |
| hindsight | 32 | 20,848 | 18,422 | 17,730 to 24,533 | 0.990 | 1.09 |  |
| ppo | 160 | 51,756 | 31,302 | 43,221 to 60,949 | 0.800 | 0.55 | 48,529, 53,639, 48,470, 54,977, 53,165 |
| ppo_tuned | 160 | 34,320 | 23,433 | 30,205 to 38,811 | 0.867 | 0.86 | 34,758, 34,672, 31,791, 33,991, 36,386 |

### fleet2: max_distance, 2 balloons
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 98,842 | 82,804 | 76,826 to 121,594 | 3805.198 | 0.00 |  |
| greedy | 32 | 101,946 | 88,109 | 82,510 to 122,905 | 3943.341 | 0.04 |  |
| fixed_plan | 32 | 169,736 | 162,538 | 146,925 to 191,423 | 6439.380 | 0.86 |  |
| mpc_blind | 32 | 179,249 | 170,437 | 155,206 to 203,047 | 6945.762 | 0.98 |  |
| mpc | 32 | 181,054 | 171,678 | 157,436 to 204,187 | 7014.776 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 180,325 | 170,768 | 157,116 to 203,440 | 6949.193 | 0.99 |  |
| mpc (own belief, own planning) | 32 | 181,013 | 170,799 | 157,553 to 204,091 | 7026.067 | 1.00 |  |
| mpc (shared belief, own planning) | 32 | 181,621 | 171,568 | 158,082 to 204,904 | 7056.734 | 1.01 |  |
| mpc_truth | 32 | 187,863 | 181,196 | 163,065 to 211,296 | 7199.342 | 1.08 |  |
| hindsight | 32 | 193,613 | 184,586 | 169,507 to 217,259 | 7705.983 | 1.15 |  |

### fleet2: reach, 2 balloons
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 88,053 | 84,608 | 72,916 to 104,952 | 0.156 | 0.00 |  |
| greedy | 32 | 90,702 | 89,868 | 79,291 to 103,470 | 0.141 | -0.06 |  |
| fixed_plan | 32 | 68,552 | 70,199 | 58,097 to 79,835 | 0.234 | 0.45 |  |
| mpc_blind | 32 | 48,372 | 43,734 | 38,098 to 60,159 | 0.406 | 0.91 |  |
| mpc | 32 | 44,582 | 37,974 | 34,281 to 56,503 | 0.469 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 44,822 | 38,075 | 34,462 to 57,150 | 0.469 | 0.99 |  |
| mpc (own belief, own planning) | 32 | 47,003 | 41,285 | 36,426 to 59,054 | 0.469 | 0.94 |  |
| mpc (shared belief, own planning) | 32 | 47,938 | 40,998 | 37,002 to 60,438 | 0.453 | 0.92 |  |
| mpc_truth | 32 | 38,411 | 32,962 | 29,780 to 48,728 | 0.547 | 1.14 |  |
| hindsight | 32 | 37,024 | 32,214 | 28,973 to 46,356 | 0.578 | 1.17 |  |

### fleet2: station_keeping, 2 balloons
split test

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.034 | 0.026 | 0.026 to 0.045 | 0.034 | 0.00 |  |
| greedy | 32 | 0.094 | 0.030 | 0.035 to 0.169 | 0.094 | 1.12 |  |
| mpc_blind | 32 | 0.063 | 0.030 | 0.032 to 0.108 | 0.063 | 0.53 |  |
| mpc | 32 | 0.088 | 0.033 | 0.040 to 0.145 | 0.088 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 0.084 | 0.032 | 0.042 to 0.134 | 0.084 | 0.93 |  |
| mpc (own belief, own planning) | 32 | 0.104 | 0.035 | 0.046 to 0.175 | 0.104 | 1.30 |  |
| mpc (shared belief, own planning) | 32 | 0.085 | 0.033 | 0.034 to 0.146 | 0.085 | 0.96 |  |
| mpc_truth | 32 | 0.149 | 0.042 | 0.069 to 0.244 | 0.149 | 2.14 |  |

### fleet2: waypoints, 2 balloons
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 123,747 | 116,712 | 98,712 to 151,299 | 0.521 | 0.00 |  |
| greedy | 32 | 107,139 | 89,438 | 81,461 to 137,071 | 0.583 | 0.20 |  |
| fixed_plan | 32 | 78,161 | 61,749 | 55,638 to 106,183 | 0.656 | 0.54 |  |
| mpc_blind | 32 | 38,205 | 26,017 | 28,239 to 50,104 | 0.885 | 1.02 |  |
| mpc | 32 | 39,483 | 30,045 | 30,298 to 50,177 | 0.833 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 39,873 | 28,656 | 30,051 to 51,518 | 0.823 | 1.00 |  |
| mpc (own belief, own planning) | 32 | 42,329 | 31,762 | 32,087 to 54,425 | 0.823 | 0.97 |  |
| mpc (shared belief, own planning) | 32 | 39,126 | 29,345 | 30,206 to 49,730 | 0.875 | 1.00 |  |
| mpc_truth | 32 | 28,815 | 22,893 | 22,848 to 36,334 | 0.948 | 1.13 |  |
| hindsight | 32 | 26,310 | 23,093 | 22,360 to 30,924 | 0.990 | 1.16 |  |

### fleet8: max_distance, 8 balloons
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 100,932 | 83,809 | 78,489 to 124,526 | 3916.834 | 0.00 |  |
| greedy | 32 | 102,212 | 85,220 | 82,931 to 122,645 | 3882.767 | 0.02 |  |
| fixed_plan | 32 | 160,943 | 150,122 | 137,878 to 183,761 | 6244.299 | 0.82 |  |
| mpc_blind | 32 | 174,593 | 167,137 | 151,037 to 197,896 | 6692.742 | 1.01 |  |
| mpc | 32 | 174,051 | 167,114 | 150,703 to 196,787 | 6698.729 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 174,175 | 168,021 | 150,059 to 197,265 | 6650.293 | 1.00 |  |
| mpc (own belief, own planning) | 32 | 182,265 | 173,319 | 157,040 to 207,052 | 7036.463 | 1.11 |  |
| mpc (shared belief, own planning) | 32 | 183,772 | 174,911 | 158,081 to 208,819 | 7097.297 | 1.13 |  |
| mpc_truth | 32 | 184,610 | 175,440 | 158,928 to 209,468 | 7063.079 | 1.14 |  |
| hindsight | 32 | 187,157 | 176,097 | 163,319 to 210,966 | 7473.290 | 1.18 |  |

### fleet8: reach, 8 balloons
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 90,125 | 85,566 | 76,339 to 105,932 | 0.176 | 0.00 |  |
| greedy | 32 | 91,334 | 92,366 | 80,669 to 102,851 | 0.156 | -0.03 |  |
| fixed_plan | 32 | 68,596 | 70,359 | 58,936 to 78,855 | 0.273 | 0.50 |  |
| mpc_blind | 32 | 48,252 | 43,274 | 37,773 to 60,503 | 0.473 | 0.98 |  |
| mpc | 32 | 47,361 | 41,930 | 37,012 to 59,144 | 0.465 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 49,600 | 44,942 | 39,467 to 61,241 | 0.453 | 0.95 |  |
| mpc (own belief, own planning) | 32 | 46,368 | 41,250 | 36,439 to 57,868 | 0.473 | 1.02 |  |
| mpc (shared belief, own planning) | 32 | 44,077 | 38,514 | 34,520 to 55,163 | 0.480 | 1.08 |  |
| mpc_truth | 32 | 39,027 | 33,089 | 30,335 to 49,322 | 0.586 | 1.19 |  |
| hindsight | 32 | 40,593 | 35,972 | 32,521 to 49,814 | 0.570 | 1.16 |  |

### fleet8: station_keeping, 8 balloons
split test

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.068 | 0.055 | 0.050 to 0.089 | 0.068 | 0.00 |  |
| greedy | 32 | 0.174 | 0.086 | 0.105 to 0.254 | 0.174 | 0.77 |  |
| mpc_blind | 32 | 0.123 | 0.090 | 0.088 to 0.163 | 0.123 | 0.40 |  |
| mpc | 32 | 0.206 | 0.116 | 0.127 to 0.296 | 0.206 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 0.167 | 0.108 | 0.112 to 0.225 | 0.167 | 0.72 |  |
| mpc (own belief, own planning) | 32 | 0.214 | 0.114 | 0.130 to 0.308 | 0.214 | 1.06 |  |
| mpc (shared belief, own planning) | 32 | 0.219 | 0.112 | 0.131 to 0.318 | 0.219 | 1.09 |  |
| mpc_truth | 32 | 0.251 | 0.148 | 0.162 to 0.347 | 0.251 | 1.32 |  |

### fleet8: waypoints, 8 balloons
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 76,182 | 67,108 | 58,074 to 96,302 | 0.677 | 0.00 |  |
| greedy | 32 | 45,166 | 33,209 | 33,239 to 59,178 | 0.833 | 0.60 |  |
| fixed_plan | 32 | 36,917 | 28,066 | 27,430 to 48,468 | 0.844 | 0.75 |  |
| mpc_blind | 32 | 23,302 | 19,080 | 19,090 to 28,322 | 0.948 | 1.01 |  |
| mpc | 32 | 24,073 | 18,953 | 19,451 to 29,605 | 0.948 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 22,202 | 18,844 | 18,677 to 26,229 | 0.958 | 1.04 |  |
| mpc (own belief, own planning) | 32 | 26,619 | 20,511 | 20,996 to 33,164 | 0.917 | 0.95 |  |
| mpc (shared belief, own planning) | 32 | 27,360 | 20,711 | 21,541 to 34,203 | 0.917 | 0.94 |  |
| mpc_truth | 32 | 20,028 | 17,574 | 17,116 to 23,504 | 0.990 | 1.08 |  |
| hindsight | 32 | 19,817 | 17,569 | 16,985 to 23,195 | 0.990 | 1.08 |  |

### fleet_physics: max_distance, 4 balloons
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 99,730 | 82,562 | 77,284 to 123,330 | 3870.756 | 0.00 |  |
| greedy | 32 | 101,748 | 83,432 | 81,637 to 123,545 | 3880.964 | 0.03 |  |
| fixed_plan | 32 | 149,367 | 136,697 | 124,046 to 174,226 | 5514.685 | 0.78 |  |
| mpc_blind | 32 | 161,862 | 151,330 | 135,560 to 187,387 | 5971.496 | 0.98 |  |
| mpc | 32 | 163,125 | 150,970 | 136,892 to 189,086 | 6005.160 | 1.00 |  |
| mpc_truth | 32 | 171,920 | 159,406 | 145,163 to 198,675 | 6415.354 | 1.14 |  |
| hindsight | 32 | 169,648 | 156,245 | 143,357 to 196,182 | 6449.233 | 1.10 |  |
| ppo | 160 | 141,406 | 136,414 | 132,757 to 149,709 | 5339.069 | 0.66 | 141,037, 137,165, 138,862, 142,646, 147,318 |
| ppo_tuned | 160 | 152,100 | 144,054 | 142,052 to 161,772 | 5703.080 | 0.83 | 152,003, 149,783, 151,434, 154,346, 152,934 |

### fleet_physics: reach, 4 balloons
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 91,243 | 89,923 | 76,509 to 107,332 | 0.172 | 0.00 |  |
| greedy | 32 | 95,264 | 97,791 | 81,530 to 109,278 | 0.148 | -0.10 |  |
| fixed_plan | 32 | 78,747 | 74,726 | 69,168 to 89,314 | 0.195 | 0.31 |  |
| mpc_blind | 32 | 54,692 | 49,932 | 42,886 to 68,419 | 0.367 | 0.92 |  |
| mpc | 32 | 51,399 | 46,350 | 40,145 to 64,239 | 0.391 | 1.00 |  |
| mpc_truth | 32 | 49,529 | 44,810 | 38,833 to 62,065 | 0.453 | 1.05 |  |
| hindsight | 32 | 47,559 | 42,338 | 37,584 to 59,050 | 0.484 | 1.10 |  |
| ppo | 160 | 71,604 | 63,073 | 64,719 to 79,162 | 0.269 | 0.49 | 64,914, 73,601, 73,429, 78,213, 67,863 |
| ppo_tuned | 160 | 55,362 | 50,241 | 49,855 to 61,171 | 0.400 | 0.90 | 56,743, 54,536, 54,348, 55,704, 55,481 |

### fleet_physics: station_keeping, 4 balloons
split test

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.047 | 0.030 | 0.032 to 0.065 | 0.047 | 0.00 |  |
| greedy | 32 | 0.098 | 0.049 | 0.055 to 0.152 | 0.098 | 1.04 |  |
| mpc_blind | 32 | 0.066 | 0.038 | 0.038 to 0.104 | 0.066 | 0.39 |  |
| mpc | 32 | 0.096 | 0.046 | 0.047 to 0.161 | 0.096 | 1.00 |  |
| mpc_truth | 32 | 0.160 | 0.069 | 0.086 to 0.248 | 0.160 | 2.30 |  |

### fleet_physics: waypoints, 4 balloons
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 91,721 | 85,178 | 71,299 to 114,856 | 0.625 | 0.00 |  |
| greedy | 32 | 72,824 | 56,326 | 53,585 to 95,359 | 0.708 | 0.33 |  |
| fixed_plan | 32 | 59,630 | 48,544 | 44,557 to 76,872 | 0.729 | 0.55 |  |
| mpc_blind | 32 | 32,447 | 25,796 | 25,165 to 41,254 | 0.865 | 1.02 |  |
| mpc | 32 | 33,871 | 27,121 | 26,118 to 42,933 | 0.865 | 1.00 |  |
| mpc_truth | 32 | 27,569 | 22,129 | 21,846 to 34,537 | 0.906 | 1.11 |  |
| hindsight | 32 | 27,957 | 23,386 | 22,421 to 34,732 | 0.906 | 1.10 |  |
| ppo | 160 | 54,877 | 37,440 | 46,967 to 63,465 | 0.788 | 0.64 | 53,416, 53,316, 55,414, 50,610, 61,629 |
| ppo_tuned | 160 | 38,761 | 27,059 | 34,073 to 43,850 | 0.835 | 0.92 | 39,126, 35,567, 41,183, 37,475, 40,456 |

### fleet_physics_season: max_distance, 4 balloons
split season, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 252,817 | 262,946 | 227,021 to 276,145 | 8546.310 | 0.00 |  |
| greedy | 32 | 261,949 | 273,106 | 234,702 to 285,839 | 8650.690 | 0.13 |  |
| fixed_plan | 32 | 316,435 | 311,103 | 290,530 to 340,527 | 10391.159 | 0.89 |  |
| mpc_blind | 32 | 325,025 | 319,020 | 299,163 to 349,224 | 10676.558 | 1.01 |  |
| mpc | 32 | 324,358 | 318,808 | 299,029 to 348,578 | 10536.757 | 1.00 |  |
| mpc_truth | 32 | 330,351 | 322,437 | 305,663 to 353,649 | 10658.236 | 1.08 |  |
| hindsight | 32 | 335,318 | 329,624 | 310,062 to 358,560 | 11280.987 | 1.15 |  |
| ppo | 160 | 315,089 | 308,089 | 305,074 to 324,780 | 10285.140 | 0.87 | 317,304, 317,431, 315,086, 317,120, 308,504 |
| ppo_tuned | 160 | 316,481 | 308,990 | 306,051 to 326,467 | 10249.474 | 0.89 | 317,586, 314,878, 315,753, 316,514, 317,673 |

### fleet_physics_season: reach, 4 balloons
split season, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 155,519 | 147,316 | 123,590 to 189,995 | 0.234 | 0.00 |  |
| greedy | 32 | 159,302 | 152,019 | 126,212 to 195,593 | 0.266 | -0.09 |  |
| fixed_plan | 32 | 140,213 | 134,380 | 106,663 to 176,476 | 0.289 | 0.35 |  |
| mpc_blind | 32 | 113,497 | 97,016 | 82,370 to 148,794 | 0.336 | 0.97 |  |
| mpc | 32 | 112,231 | 95,291 | 81,734 to 146,920 | 0.328 | 1.00 |  |
| mpc_truth | 32 | 106,388 | 88,380 | 75,675 to 141,699 | 0.352 | 1.13 |  |
| hindsight | 32 | 107,251 | 89,033 | 76,797 to 141,923 | 0.352 | 1.12 |  |
| ppo | 160 | 140,227 | 130,658 | 125,633 to 155,658 | 0.239 | 0.35 | 142,735, 137,548, 140,134, 137,550, 143,166 |
| ppo_tuned | 160 | 136,287 | 124,218 | 121,076 to 151,875 | 0.280 | 0.44 | 136,850, 136,170, 135,002, 135,604, 137,810 |

### fleet_physics_season: station_keeping, 4 balloons
split season

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.105 | 0.098 | 0.080 to 0.128 | 0.105 | 0.00 |  |
| greedy | 32 | 0.235 | 0.195 | 0.168 to 0.302 | 0.235 | 0.81 |  |
| mpc_blind | 32 | 0.161 | 0.098 | 0.108 to 0.216 | 0.161 | 0.35 |  |
| mpc | 32 | 0.265 | 0.194 | 0.180 to 0.355 | 0.265 | 1.00 |  |
| mpc_truth | 32 | 0.371 | 0.315 | 0.267 to 0.475 | 0.371 | 1.66 |  |

### fleet_physics_season: waypoints, 4 balloons
split season, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 34,080 | 10,673 | 17,869 to 53,857 | 0.927 | 0.00 |  |
| greedy | 32 | 53,201 | 10,922 | 22,897 to 90,774 | 0.896 | -1.29 |  |
| fixed_plan | 32 | 25,651 | 7,661 | 12,215 to 42,335 | 0.938 | 0.57 |  |
| mpc_blind | 32 | 19,050 | 7,679 | 10,193 to 30,274 | 0.958 | 1.02 |  |
| mpc | 32 | 19,274 | 7,621 | 10,488 to 30,130 | 0.948 | 1.00 |  |
| mpc_truth | 32 | 17,826 | 7,554 | 9,680 to 28,405 | 0.958 | 1.10 |  |
| hindsight | 32 | 17,809 | 7,567 | 9,750 to 27,992 | 0.958 | 1.10 |  |
| ppo | 160 | 56,586 | 14,594 | 43,521 to 70,644 | 0.867 | -1.52 | 59,848, 47,727, 58,984, 59,455, 56,913 |
| ppo_tuned | 160 | 47,140 | 9,665 | 35,675 to 59,976 | 0.890 | -0.88 | 47,215, 57,482, 38,067, 46,869, 46,065 |

### fleet_physics_train: max_distance, 4 balloons
split train, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 75,553 | 72,872 | 62,460 to 88,412 | 2744.489 | 0.00 |  |
| greedy | 32 | 80,936 | 78,775 | 70,306 to 91,273 | 2781.166 | 0.09 |  |
| fixed_plan | 32 | 126,307 | 121,868 | 110,651 to 141,272 | 4641.384 | 0.82 |  |
| mpc_blind | 32 | 137,424 | 132,685 | 122,102 to 152,231 | 5023.986 | 0.99 |  |
| mpc | 32 | 137,751 | 135,217 | 122,602 to 152,176 | 5080.745 | 1.00 |  |
| mpc_truth | 32 | 142,150 | 138,830 | 127,427 to 156,435 | 5288.579 | 1.07 |  |
| hindsight | 32 | 145,111 | 143,392 | 130,619 to 158,766 | 5516.555 | 1.12 |  |
| ppo | 160 | 134,598 | 129,940 | 128,107 to 141,157 | 4991.743 | 0.95 | 136,717, 133,601, 130,724, 136,457, 135,491 |
| ppo_tuned | 160 | 139,539 | 135,906 | 133,305 to 145,746 | 5172.016 | 1.03 | 139,617, 139,840, 139,667, 139,500, 139,069 |

### fleet_physics_train: reach, 4 balloons
split train, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 85,476 | 84,316 | 74,013 to 98,067 | 0.133 | 0.00 |  |
| greedy | 32 | 87,487 | 84,945 | 76,438 to 99,999 | 0.125 | -0.05 |  |
| fixed_plan | 32 | 66,438 | 65,995 | 55,574 to 78,545 | 0.242 | 0.48 |  |
| mpc_blind | 32 | 45,016 | 41,116 | 35,890 to 55,286 | 0.484 | 1.02 |  |
| mpc | 32 | 45,714 | 41,143 | 36,295 to 56,544 | 0.492 | 1.00 |  |
| mpc_truth | 32 | 41,995 | 36,705 | 33,267 to 51,912 | 0.555 | 1.09 |  |
| hindsight | 32 | 40,127 | 35,916 | 32,058 to 49,320 | 0.586 | 1.14 |  |
| ppo | 160 | 52,699 | 47,624 | 47,759 to 57,855 | 0.384 | 0.82 | 52,528, 53,429, 51,054, 52,608, 53,878 |
| ppo_tuned | 160 | 50,351 | 44,546 | 45,829 to 55,253 | 0.448 | 0.88 | 49,651, 49,637, 50,168, 50,824, 51,475 |

### fleet_physics_train: station_keeping, 4 balloons
split train

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.085 | 0.061 | 0.060 to 0.112 | 0.085 | 0.00 |  |
| greedy | 32 | 0.246 | 0.216 | 0.179 to 0.310 | 0.246 | 0.73 |  |
| mpc_blind | 32 | 0.159 | 0.102 | 0.100 to 0.225 | 0.159 | 0.34 |  |
| mpc | 32 | 0.305 | 0.256 | 0.222 to 0.387 | 0.305 | 1.00 |  |
| mpc_truth | 32 | 0.444 | 0.419 | 0.329 to 0.547 | 0.444 | 1.63 |  |

### fleet_physics_train: waypoints, 4 balloons
split train, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 96,024 | 81,140 | 76,135 to 118,454 | 0.521 | 0.00 |  |
| greedy | 32 | 71,082 | 63,974 | 55,849 to 89,107 | 0.646 | 0.42 |  |
| fixed_plan | 32 | 47,055 | 39,912 | 36,227 to 59,687 | 0.760 | 0.83 |  |
| mpc_blind | 32 | 36,551 | 29,244 | 28,039 to 46,802 | 0.854 | 1.01 |  |
| mpc | 32 | 37,094 | 30,445 | 28,721 to 47,246 | 0.833 | 1.00 |  |
| mpc_truth | 32 | 32,563 | 25,207 | 24,785 to 42,018 | 0.875 | 1.08 |  |
| hindsight | 32 | 33,088 | 26,687 | 25,524 to 42,226 | 0.865 | 1.07 |  |
| ppo | 160 | 45,690 | 32,913 | 39,976 to 51,791 | 0.798 | 0.85 | 46,677, 45,139, 46,095, 47,269, 43,268 |
| ppo_tuned | 160 | 43,601 | 32,078 | 38,504 to 49,217 | 0.798 | 0.89 | 42,799, 42,820, 42,808, 45,092, 44,485 |

### fleet_season: max_distance, 4 balloons
split season, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 254,079 | 262,936 | 228,632 to 276,696 | 8545.399 | 0.00 |  |
| greedy | 32 | 257,676 | 267,813 | 229,695 to 282,059 | 8458.827 | 0.04 |  |
| fixed_plan | 32 | 327,184 | 325,432 | 300,409 to 351,813 | 10673.324 | 0.90 |  |
| mpc_blind | 32 | 334,278 | 332,874 | 308,123 to 358,241 | 10783.923 | 0.99 |  |
| mpc | 32 | 335,220 | 332,147 | 308,619 to 359,404 | 10802.870 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 332,248 | 327,060 | 306,219 to 356,459 | 10659.913 | 0.96 |  |
| mpc (own belief, own planning) | 32 | 336,566 | 333,209 | 310,973 to 360,423 | 10898.236 | 1.02 |  |
| mpc (shared belief, own planning) | 32 | 338,251 | 335,906 | 312,424 to 361,881 | 10973.240 | 1.04 |  |
| mpc_truth | 32 | 342,311 | 337,465 | 317,159 to 365,454 | 10921.254 | 1.09 |  |
| hindsight | 32 | 351,942 | 346,889 | 325,934 to 376,234 | 11773.058 | 1.21 |  |
| ppo | 160 | 317,091 | 310,134 | 306,596 to 326,982 | 10227.514 | 0.78 | 320,655, 320,956, 315,595, 320,555, 307,695 |
| ppo_tuned | 160 | 320,395 | 312,617 | 309,533 to 330,617 | 10244.003 | 0.82 | 320,892, 319,214, 319,744, 320,348, 321,775 |

### fleet_season: reach, 4 balloons
split season, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 153,146 | 146,095 | 121,221 to 188,439 | 0.258 | 0.00 |  |
| greedy | 32 | 169,105 | 163,428 | 140,474 to 199,601 | 0.227 | -0.29 |  |
| fixed_plan | 32 | 125,642 | 117,075 | 96,530 to 158,162 | 0.344 | 0.51 |  |
| mpc_blind | 32 | 99,807 | 80,504 | 71,834 to 132,714 | 0.406 | 0.98 |  |
| mpc | 32 | 98,932 | 77,532 | 70,965 to 131,562 | 0.422 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 101,793 | 84,875 | 72,997 to 135,667 | 0.398 | 0.95 |  |
| mpc (own belief, own planning) | 32 | 98,821 | 77,026 | 69,785 to 133,196 | 0.422 | 1.00 |  |
| mpc (shared belief, own planning) | 32 | 97,218 | 76,923 | 68,859 to 130,496 | 0.430 | 1.03 |  |
| mpc_truth | 32 | 79,296 | 55,285 | 53,443 to 108,694 | 0.516 | 1.36 |  |
| hindsight | 32 | 77,510 | 52,776 | 51,925 to 106,930 | 0.523 | 1.40 |  |
| ppo | 160 | 133,931 | 121,191 | 119,522 to 148,751 | 0.273 | 0.35 | 139,276, 129,854, 134,235, 131,804, 134,488 |
| ppo_tuned | 160 | 130,214 | 115,593 | 115,350 to 145,319 | 0.303 | 0.42 | 129,856, 126,821, 130,400, 130,369, 133,623 |

### fleet_season: station_keeping, 4 balloons
split season

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.106 | 0.075 | 0.073 to 0.141 | 0.106 | 0.00 |  |
| greedy | 32 | 0.299 | 0.229 | 0.204 to 0.395 | 0.299 | 0.78 |  |
| mpc_blind | 32 | 0.202 | 0.151 | 0.142 to 0.264 | 0.202 | 0.39 |  |
| mpc | 32 | 0.353 | 0.328 | 0.266 to 0.436 | 0.353 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 0.372 | 0.337 | 0.277 to 0.464 | 0.372 | 1.07 |  |
| mpc (own belief, own planning) | 32 | 0.421 | 0.394 | 0.312 to 0.525 | 0.421 | 1.27 |  |
| mpc (shared belief, own planning) | 32 | 0.433 | 0.402 | 0.318 to 0.541 | 0.433 | 1.32 |  |
| mpc_truth | 32 | 0.584 | 0.626 | 0.453 to 0.704 | 0.584 | 1.94 |  |

### fleet_season: waypoints, 4 balloons
split season, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 29,392 | 10,274 | 14,744 to 48,273 | 0.948 | 0.00 |  |
| greedy | 32 | 38,947 | 9,937 | 18,364 to 65,068 | 0.927 | -0.72 |  |
| fixed_plan | 32 | 21,119 | 8,312 | 10,849 to 34,986 | 0.948 | 0.62 |  |
| mpc_blind | 32 | 14,729 | 8,021 | 8,882 to 22,042 | 0.969 | 1.10 |  |
| mpc | 32 | 16,048 | 8,097 | 9,803 to 23,930 | 0.958 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 14,768 | 8,022 | 8,931 to 21,979 | 0.969 | 1.10 |  |
| mpc (own belief, own planning) | 32 | 17,953 | 8,145 | 10,261 to 27,656 | 0.948 | 0.86 |  |
| mpc (shared belief, own planning) | 32 | 15,882 | 8,112 | 8,820 to 25,050 | 0.958 | 1.01 |  |
| mpc_truth | 32 | 11,922 | 7,926 | 8,085 to 17,374 | 0.979 | 1.31 |  |
| hindsight | 32 | 10,307 | 7,928 | 7,959 to 13,532 | 0.990 | 1.43 |  |
| ppo | 160 | 51,924 | 13,853 | 39,907 to 65,300 | 0.871 | -1.69 | 59,942, 46,527, 53,553, 58,053, 41,544 |
| ppo_tuned | 160 | 40,339 | 9,616 | 30,615 to 51,270 | 0.888 | -0.82 | 46,994, 40,511, 32,760, 40,727, 40,701 |

### fleet_train: max_distance, 4 balloons
split train, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 75,736 | 72,594 | 62,593 to 88,394 | 2761.185 | 0.00 |  |
| greedy | 32 | 82,924 | 82,572 | 71,996 to 93,291 | 2823.660 | 0.09 |  |
| fixed_plan | 32 | 140,124 | 134,487 | 123,256 to 156,455 | 5208.195 | 0.84 |  |
| mpc_blind | 32 | 152,166 | 150,310 | 136,336 to 167,070 | 5725.922 | 1.00 |  |
| mpc | 32 | 152,389 | 151,248 | 136,856 to 166,966 | 5767.175 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 151,380 | 149,538 | 135,295 to 166,554 | 5764.496 | 0.99 |  |
| mpc (own belief, own planning) | 32 | 153,575 | 150,995 | 137,674 to 168,617 | 5786.001 | 1.02 |  |
| mpc (shared belief, own planning) | 32 | 154,499 | 152,602 | 138,647 to 169,583 | 5827.496 | 1.03 |  |
| mpc_truth | 32 | 159,256 | 158,453 | 143,546 to 173,924 | 6059.128 | 1.09 |  |
| hindsight | 32 | 165,458 | 165,337 | 150,396 to 179,276 | 6529.046 | 1.17 |  |
| ppo | 160 | 146,926 | 142,782 | 140,141 to 153,655 | 5507.848 | 0.93 | 148,058, 145,718, 144,371, 148,639, 147,842 |
| ppo_tuned | 160 | 151,802 | 148,456 | 145,264 to 158,215 | 5778.333 | 0.99 | 151,792, 152,181, 152,310, 151,058, 151,671 |

### fleet_train: reach, 4 balloons
split train, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 84,566 | 83,878 | 73,520 to 96,637 | 0.125 | 0.00 |  |
| greedy | 32 | 85,879 | 84,196 | 74,690 to 98,285 | 0.133 | -0.03 |  |
| fixed_plan | 32 | 63,053 | 63,369 | 52,292 to 75,237 | 0.297 | 0.47 |  |
| mpc_blind | 32 | 39,833 | 36,082 | 31,919 to 48,828 | 0.586 | 0.97 |  |
| mpc | 32 | 38,327 | 33,907 | 30,591 to 47,161 | 0.617 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 40,209 | 36,765 | 32,465 to 49,130 | 0.555 | 0.96 |  |
| mpc (own belief, own planning) | 32 | 39,975 | 35,186 | 31,686 to 49,371 | 0.562 | 0.96 |  |
| mpc (shared belief, own planning) | 32 | 37,588 | 34,195 | 30,121 to 46,073 | 0.609 | 1.02 |  |
| mpc_truth | 32 | 30,747 | 24,652 | 24,339 to 38,514 | 0.719 | 1.16 |  |
| hindsight | 32 | 29,928 | 24,927 | 23,910 to 37,036 | 0.758 | 1.18 |  |
| ppo | 160 | 49,416 | 44,790 | 45,039 to 53,927 | 0.430 | 0.76 | 49,958, 50,672, 48,661, 47,926, 49,862 |
| ppo_tuned | 160 | 46,050 | 41,563 | 41,911 to 50,437 | 0.520 | 0.83 | 46,538, 46,183, 45,967, 45,656, 45,904 |

### fleet_train: station_keeping, 4 balloons
split train

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.093 | 0.056 | 0.062 to 0.125 | 0.093 | 0.00 |  |
| greedy | 32 | 0.270 | 0.232 | 0.198 to 0.342 | 0.270 | 0.61 |  |
| mpc_blind | 32 | 0.190 | 0.145 | 0.131 to 0.251 | 0.190 | 0.34 |  |
| mpc | 32 | 0.381 | 0.345 | 0.281 to 0.477 | 0.381 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 0.365 | 0.344 | 0.281 to 0.446 | 0.365 | 0.94 |  |
| mpc (own belief, own planning) | 32 | 0.502 | 0.528 | 0.393 to 0.598 | 0.502 | 1.42 |  |
| mpc (shared belief, own planning) | 32 | 0.468 | 0.479 | 0.372 to 0.557 | 0.468 | 1.30 |  |
| mpc_truth | 32 | 0.658 | 0.739 | 0.533 to 0.765 | 0.658 | 1.96 |  |

### fleet_train: waypoints, 4 balloons
split train, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 89,224 | 76,494 | 70,353 to 111,110 | 0.563 | 0.00 |  |
| greedy | 32 | 67,935 | 60,290 | 53,095 to 85,656 | 0.635 | 0.37 |  |
| fixed_plan | 32 | 50,486 | 41,054 | 36,602 to 67,102 | 0.792 | 0.68 |  |
| mpc_blind | 32 | 33,289 | 26,274 | 25,942 to 42,045 | 0.896 | 0.98 |  |
| mpc | 32 | 32,047 | 25,788 | 25,097 to 40,569 | 0.885 | 1.00 |  |
| mpc (own belief, joint planning) | 32 | 34,024 | 28,274 | 26,612 to 43,060 | 0.875 | 0.97 |  |
| mpc (own belief, own planning) | 32 | 35,037 | 28,905 | 27,363 to 44,138 | 0.854 | 0.95 |  |
| mpc (shared belief, own planning) | 32 | 34,418 | 28,117 | 27,159 to 43,270 | 0.865 | 0.96 |  |
| mpc_truth | 32 | 27,730 | 21,490 | 21,707 to 34,943 | 0.927 | 1.08 |  |
| hindsight | 32 | 27,483 | 22,027 | 21,804 to 34,447 | 0.948 | 1.08 |  |
| ppo | 160 | 44,146 | 31,379 | 38,482 to 50,386 | 0.823 | 0.79 | 42,380, 45,158, 45,710, 45,292, 42,192 |
| ppo_tuned | 160 | 40,187 | 28,910 | 35,163 to 45,699 | 0.833 | 0.86 | 41,387, 39,219, 40,458, 40,722, 39,147 |

### forecast_shift: max_distance
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 157,459 | 154,454 | 148,148 to 166,351 | 6007.931 | 0.70 | 155,778, 158,378, 154,786, 160,032, 158,321 |
| ppo_tuned | 160 | 166,478 | 163,096 | 156,484 to 176,017 | 6422.631 | 0.81 | 169,660, 168,132, 165,282, 168,756, 160,561 |

### forecast_shift: reach
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 57,620 | 51,076 | 51,644 to 63,880 | 0.331 | 0.76 | 65,050, 54,913, 51,115, 60,576, 56,443 |
| ppo_tuned | 160 | 49,818 | 43,675 | 44,697 to 55,057 | 0.412 | 0.95 | 52,429, 47,888, 49,986, 50,099, 48,685 |

### forecast_shift: waypoints
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 100,123 | 70,984 | 84,556 to 117,269 | 0.633 | 0.49 | 107,201, 115,911, 96,477, 82,920, 98,105 |
| ppo_tuned | 160 | 64,256 | 52,544 | 56,889 to 71,858 | 0.725 | 0.85 | 55,792, 64,275, 63,949, 64,973, 72,292 |

### month_2022-02: max_distance
split 2022-02, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 253,660 | 252,166 | 228,662 to 276,129 | 8869.867 | 0.00 |  |
| greedy | 32 | 255,853 | 260,723 | 229,216 to 280,909 | 9130.467 | 0.02 |  |
| fixed_plan | 32 | 352,063 | 347,277 | 325,182 to 378,037 | 11125.706 | 0.95 |  |
| mpc_blind | 32 | 355,534 | 346,380 | 329,062 to 381,070 | 11329.719 | 0.98 |  |
| mpc | 32 | 357,755 | 349,359 | 331,886 to 382,717 | 11505.840 | 1.00 |  |
| mpc_truth | 32 | 363,613 | 353,774 | 337,780 to 388,790 | 11565.933 | 1.06 |  |
| hindsight | 32 | 369,968 | 363,987 | 344,780 to 394,663 | 12098.942 | 1.12 |  |

### month_2022-02: reach
split 2022-02, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 133,846 | 118,708 | 96,677 to 175,526 | 0.375 | 0.00 |  |
| greedy | 32 | 137,392 | 124,373 | 99,743 to 179,352 | 0.375 | -0.06 |  |
| fixed_plan | 32 | 127,932 | 102,466 | 85,404 to 174,239 | 0.438 | 0.10 |  |
| mpc_blind | 32 | 87,137 | 61,551 | 57,082 to 122,205 | 0.438 | 0.77 |  |
| mpc | 32 | 73,519 | 39,020 | 44,624 to 108,598 | 0.531 | 1.00 |  |
| mpc_truth | 32 | 60,810 | 25,863 | 34,165 to 92,002 | 0.594 | 1.21 |  |
| hindsight | 32 | 58,467 | 22,282 | 32,545 to 89,116 | 0.656 | 1.25 |  |

### month_2022-02: station_keeping
split 2022-02

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.076 | 0.058 | 0.057 to 0.097 | 0.076 | 0.00 |  |
| greedy | 32 | 0.282 | 0.234 | 0.198 to 0.365 | 0.282 | 0.89 |  |
| mpc_blind | 32 | 0.134 | 0.105 | 0.095 to 0.183 | 0.134 | 0.25 |  |
| mpc | 32 | 0.309 | 0.277 | 0.231 to 0.385 | 0.309 | 1.00 |  |
| mpc_truth | 32 | 0.523 | 0.539 | 0.423 to 0.614 | 0.523 | 1.92 |  |

### month_2022-02: waypoints
split 2022-02, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 130,668 | 58,645 | 74,424 to 197,269 | 0.781 | 0.00 |  |
| greedy | 32 | 158,842 | 103,991 | 100,853 to 227,373 | 0.750 | -0.64 |  |
| fixed_plan | 32 | 165,536 | 120,830 | 105,286 to 233,354 | 0.771 | -0.79 |  |
| mpc_blind | 32 | 90,217 | 33,254 | 48,120 to 142,622 | 0.833 | 0.92 |  |
| mpc | 32 | 86,705 | 27,792 | 44,150 to 139,378 | 0.823 | 1.00 |  |
| mpc_truth | 32 | 43,446 | 12,312 | 20,353 to 71,930 | 0.927 | 1.98 |  |
| hindsight | 32 | 41,600 | 12,422 | 19,098 to 70,180 | 0.938 | 2.03 |  |

### month_2022-03: max_distance
split 2022-03, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 219,866 | 228,469 | 191,739 to 245,393 | 7036.135 | 0.00 |  |
| greedy | 32 | 233,908 | 241,238 | 204,045 to 261,107 | 7933.483 | 0.13 |  |
| fixed_plan | 32 | 323,857 | 320,025 | 293,410 to 352,247 | 10703.214 | 0.93 |  |
| mpc_blind | 32 | 330,999 | 323,872 | 304,004 to 357,209 | 10929.116 | 0.99 |  |
| mpc | 32 | 331,771 | 325,692 | 304,289 to 357,744 | 10856.518 | 1.00 |  |
| mpc_truth | 32 | 339,901 | 333,784 | 312,445 to 366,533 | 11080.576 | 1.07 |  |
| hindsight | 32 | 348,066 | 342,068 | 320,953 to 374,616 | 11716.386 | 1.15 |  |

### month_2022-03: reach
split 2022-03, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 142,965 | 148,688 | 110,496 to 177,702 | 0.219 | 0.00 |  |
| greedy | 32 | 154,273 | 165,237 | 121,034 to 190,237 | 0.219 | -0.18 |  |
| fixed_plan | 32 | 129,353 | 118,897 | 93,474 to 168,571 | 0.312 | 0.22 |  |
| mpc_blind | 32 | 85,283 | 67,376 | 59,597 to 113,828 | 0.375 | 0.94 |  |
| mpc | 32 | 81,304 | 61,105 | 54,938 to 110,234 | 0.438 | 1.00 |  |
| mpc_truth | 32 | 63,145 | 30,385 | 37,834 to 91,783 | 0.562 | 1.29 |  |
| hindsight | 32 | 56,797 | 22,977 | 32,474 to 84,312 | 0.625 | 1.40 |  |

### month_2022-03: station_keeping
split 2022-03

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.072 | 0.059 | 0.055 to 0.091 | 0.072 | 0.00 |  |
| greedy | 32 | 0.235 | 0.159 | 0.160 to 0.311 | 0.235 | 1.10 |  |
| mpc_blind | 32 | 0.143 | 0.106 | 0.103 to 0.189 | 0.143 | 0.48 |  |
| mpc | 32 | 0.219 | 0.188 | 0.162 to 0.279 | 0.219 | 1.00 |  |
| mpc_truth | 32 | 0.478 | 0.465 | 0.368 to 0.580 | 0.478 | 2.76 |  |

### month_2022-03: waypoints
split 2022-03, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 164,524 | 121,772 | 110,085 to 227,125 | 0.646 | 0.00 |  |
| greedy | 32 | 202,337 | 167,388 | 144,369 to 271,860 | 0.615 | -0.39 |  |
| fixed_plan | 32 | 100,222 | 45,366 | 57,073 to 150,425 | 0.802 | 0.66 |  |
| mpc_blind | 32 | 59,880 | 30,609 | 36,375 to 87,354 | 0.844 | 1.07 |  |
| mpc | 32 | 66,959 | 37,952 | 42,019 to 95,479 | 0.813 | 1.00 |  |
| mpc_truth | 32 | 37,725 | 12,464 | 21,057 to 57,583 | 0.896 | 1.30 |  |
| hindsight | 32 | 35,437 | 12,399 | 19,641 to 54,309 | 0.906 | 1.32 |  |

### month_2022-04: max_distance
split 2022-04, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 182,951 | 178,230 | 157,168 to 207,399 | 6436.918 | 0.00 |  |
| greedy | 32 | 177,043 | 175,184 | 148,979 to 203,621 | 6322.605 | -0.06 |  |
| fixed_plan | 32 | 268,225 | 269,153 | 237,156 to 297,631 | 9191.884 | 0.90 |  |
| mpc_blind | 32 | 277,119 | 278,584 | 245,804 to 306,739 | 9697.001 | 1.00 |  |
| mpc | 32 | 277,350 | 278,180 | 245,871 to 307,436 | 9661.403 | 1.00 |  |
| mpc_truth | 32 | 282,879 | 285,719 | 250,611 to 313,288 | 9748.063 | 1.06 |  |
| hindsight | 32 | 287,221 | 290,716 | 256,537 to 315,940 | 10324.601 | 1.10 |  |

### month_2022-04: reach
split 2022-04, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 109,865 | 107,256 | 86,541 to 135,816 | 0.219 | 0.00 |  |
| greedy | 32 | 106,583 | 99,487 | 82,303 to 133,638 | 0.219 | 0.06 |  |
| fixed_plan | 32 | 79,987 | 65,868 | 58,235 to 105,630 | 0.344 | 0.51 |  |
| mpc_blind | 32 | 61,604 | 53,012 | 44,730 to 80,819 | 0.344 | 0.82 |  |
| mpc | 32 | 51,222 | 38,825 | 35,496 to 69,420 | 0.500 | 1.00 |  |
| mpc_truth | 32 | 36,175 | 20,402 | 23,183 to 51,458 | 0.688 | 1.26 |  |
| hindsight | 32 | 32,347 | 16,776 | 20,348 to 47,105 | 0.750 | 1.32 |  |

### month_2022-04: station_keeping
split 2022-04

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.079 | 0.052 | 0.055 to 0.107 | 0.079 | 0.00 |  |
| greedy | 32 | 0.190 | 0.114 | 0.120 to 0.264 | 0.190 | 0.78 |  |
| mpc_blind | 32 | 0.119 | 0.094 | 0.086 to 0.153 | 0.119 | 0.28 |  |
| mpc | 32 | 0.221 | 0.173 | 0.155 to 0.286 | 0.221 | 1.00 |  |
| mpc_truth | 32 | 0.438 | 0.401 | 0.332 to 0.542 | 0.438 | 2.53 |  |

### month_2022-04: waypoints
split 2022-04, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 139,317 | 113,411 | 97,317 to 187,502 | 0.635 | 0.00 |  |
| greedy | 32 | 146,027 | 130,157 | 108,194 to 189,572 | 0.604 | -0.09 |  |
| fixed_plan | 32 | 123,767 | 88,060 | 83,364 to 169,245 | 0.677 | 0.21 |  |
| mpc_blind | 32 | 76,536 | 62,189 | 54,783 to 100,985 | 0.729 | 0.86 |  |
| mpc | 32 | 66,066 | 43,741 | 44,008 to 92,458 | 0.760 | 1.00 |  |
| mpc_truth | 32 | 26,949 | 17,477 | 19,252 to 35,959 | 0.917 | 1.53 |  |
| hindsight | 32 | 25,471 | 16,947 | 17,978 to 34,326 | 0.948 | 1.55 |  |

### month_2022-05: max_distance
split 2022-05, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 123,871 | 116,200 | 105,617 to 141,698 | 4585.210 | 0.00 |  |
| greedy | 32 | 122,838 | 116,665 | 105,567 to 140,031 | 4663.403 | -0.01 |  |
| fixed_plan | 32 | 225,069 | 224,289 | 192,672 to 254,647 | 8201.490 | 0.95 |  |
| mpc_blind | 32 | 229,635 | 228,103 | 196,691 to 260,121 | 8374.345 | 0.99 |  |
| mpc | 32 | 230,610 | 227,453 | 198,210 to 260,897 | 8383.035 | 1.00 |  |
| mpc_truth | 32 | 236,811 | 232,788 | 205,686 to 266,638 | 8514.241 | 1.06 |  |
| hindsight | 32 | 243,864 | 234,747 | 212,823 to 273,691 | 9197.728 | 1.12 |  |

### month_2022-05: reach
split 2022-05, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 74,911 | 75,803 | 60,238 to 91,220 | 0.281 | 0.00 |  |
| greedy | 32 | 77,692 | 75,378 | 64,967 to 92,146 | 0.188 | -0.07 |  |
| fixed_plan | 32 | 63,501 | 57,752 | 48,408 to 81,308 | 0.312 | 0.30 |  |
| mpc_blind | 32 | 39,213 | 34,567 | 30,132 to 49,497 | 0.438 | 0.93 |  |
| mpc | 32 | 36,506 | 30,430 | 27,611 to 46,985 | 0.500 | 1.00 |  |
| mpc_truth | 32 | 25,945 | 18,598 | 18,886 to 34,400 | 0.719 | 1.28 |  |
| hindsight | 32 | 28,755 | 22,839 | 21,421 to 37,583 | 0.688 | 1.20 |  |

### month_2022-05: station_keeping
split 2022-05

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.071 | 0.050 | 0.050 to 0.097 | 0.071 | 0.00 |  |
| greedy | 32 | 0.244 | 0.163 | 0.161 to 0.328 | 0.244 | 1.25 |  |
| mpc_blind | 32 | 0.137 | 0.094 | 0.093 to 0.190 | 0.137 | 0.48 |  |
| mpc | 32 | 0.209 | 0.169 | 0.152 to 0.270 | 0.209 | 1.00 |  |
| mpc_truth | 32 | 0.415 | 0.363 | 0.304 to 0.525 | 0.415 | 2.49 |  |

### month_2022-05: waypoints
split 2022-05, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 98,352 | 83,108 | 73,064 to 127,670 | 0.604 | 0.00 |  |
| greedy | 32 | 113,780 | 106,578 | 87,577 to 143,655 | 0.563 | -0.29 |  |
| fixed_plan | 32 | 124,830 | 91,551 | 78,509 to 185,925 | 0.635 | -0.50 |  |
| mpc_blind | 32 | 51,893 | 42,803 | 38,408 to 67,735 | 0.781 | 0.87 |  |
| mpc | 32 | 44,897 | 31,661 | 31,660 to 60,212 | 0.823 | 1.00 |  |
| mpc_truth | 32 | 28,988 | 17,649 | 19,781 to 40,950 | 0.938 | 1.30 |  |
| hindsight | 32 | 28,888 | 17,880 | 19,530 to 41,120 | 0.938 | 1.30 |  |

### month_2022-06: max_distance
split 2022-06, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 83,227 | 79,582 | 71,452 to 95,249 | 3056.562 | 0.00 |  |
| greedy | 32 | 85,329 | 78,101 | 70,031 to 100,383 | 3130.053 | 0.03 |  |
| fixed_plan | 32 | 163,401 | 158,171 | 143,716 to 182,814 | 5862.829 | 0.98 |  |
| mpc_blind | 32 | 162,985 | 156,387 | 144,623 to 181,272 | 5998.868 | 0.98 |  |
| mpc | 32 | 164,719 | 160,360 | 145,624 to 183,401 | 6080.365 | 1.00 |  |
| mpc_truth | 32 | 178,036 | 170,067 | 159,814 to 195,779 | 6505.551 | 1.16 |  |
| hindsight | 32 | 188,848 | 182,525 | 171,291 to 206,377 | 7589.978 | 1.30 |  |

### month_2022-06: reach
split 2022-06, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 73,587 | 69,263 | 65,368 to 83,117 | 0.062 | 0.00 |  |
| greedy | 32 | 85,089 | 79,827 | 73,286 to 98,785 | 0.094 | -0.37 |  |
| fixed_plan | 32 | 66,251 | 60,392 | 55,581 to 78,503 | 0.188 | 0.24 |  |
| mpc_blind | 32 | 44,726 | 40,418 | 36,720 to 54,297 | 0.438 | 0.94 |  |
| mpc | 32 | 42,895 | 39,472 | 35,241 to 51,983 | 0.469 | 1.00 |  |
| mpc_truth | 32 | 32,745 | 28,748 | 26,533 to 40,059 | 0.625 | 1.33 |  |
| hindsight | 32 | 31,052 | 28,915 | 25,913 to 37,141 | 0.781 | 1.39 |  |

### month_2022-06: station_keeping
split 2022-06

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.069 | 0.044 | 0.048 to 0.092 | 0.069 | 0.00 |  |
| greedy | 32 | 0.192 | 0.094 | 0.108 to 0.286 | 0.192 | 0.93 |  |
| mpc_blind | 32 | 0.102 | 0.053 | 0.060 to 0.153 | 0.102 | 0.25 |  |
| mpc | 32 | 0.201 | 0.113 | 0.125 to 0.284 | 0.201 | 1.00 |  |
| mpc_truth | 32 | 0.309 | 0.206 | 0.203 to 0.423 | 0.309 | 1.82 |  |

### month_2022-06: waypoints
split 2022-06, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 127,545 | 120,742 | 106,933 to 150,139 | 0.427 | 0.00 |  |
| greedy | 32 | 151,620 | 138,552 | 126,274 to 180,720 | 0.365 | -0.31 |  |
| fixed_plan | 32 | 92,110 | 75,359 | 67,735 to 120,788 | 0.625 | 0.45 |  |
| mpc_blind | 32 | 50,157 | 45,896 | 40,720 to 60,497 | 0.750 | 0.99 |  |
| mpc | 32 | 49,505 | 44,511 | 40,125 to 59,979 | 0.792 | 1.00 |  |
| mpc_truth | 32 | 38,944 | 33,285 | 31,424 to 47,942 | 0.865 | 1.14 |  |
| hindsight | 32 | 36,141 | 30,656 | 29,382 to 44,277 | 0.927 | 1.17 |  |

### month_2022-08: max_distance
split 2022-08, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 85,458 | 77,880 | 68,324 to 103,214 | 3142.822 | 0.00 |  |
| greedy | 32 | 93,758 | 82,870 | 73,878 to 115,650 | 3378.129 | 0.09 |  |
| fixed_plan | 32 | 165,792 | 165,650 | 145,455 to 184,819 | 6163.181 | 0.91 |  |
| mpc_blind | 32 | 172,028 | 172,873 | 150,738 to 191,852 | 6310.013 | 0.98 |  |
| mpc | 32 | 174,053 | 174,648 | 152,908 to 194,248 | 6373.578 | 1.00 |  |
| mpc_truth | 32 | 179,951 | 177,817 | 157,008 to 201,651 | 6677.444 | 1.07 |  |
| hindsight | 32 | 189,937 | 186,176 | 168,253 to 210,615 | 7440.980 | 1.18 |  |

### month_2022-08: reach
split 2022-08, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 72,578 | 76,539 | 59,606 to 86,815 | 0.219 | 0.00 |  |
| greedy | 32 | 78,179 | 77,987 | 62,924 to 94,904 | 0.219 | -0.20 |  |
| fixed_plan | 32 | 66,005 | 66,310 | 52,659 to 80,825 | 0.219 | 0.24 |  |
| mpc_blind | 32 | 45,609 | 44,400 | 36,204 to 56,057 | 0.406 | 0.98 |  |
| mpc | 32 | 45,114 | 43,374 | 35,687 to 55,604 | 0.406 | 1.00 |  |
| mpc_truth | 32 | 37,983 | 32,804 | 28,701 to 48,415 | 0.562 | 1.26 |  |
| hindsight | 32 | 35,200 | 32,104 | 27,574 to 43,968 | 0.656 | 1.36 |  |

### month_2022-08: station_keeping
split 2022-08

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.027 | 0.019 | 0.020 to 0.035 | 0.027 | 0.00 |  |
| greedy | 32 | 0.078 | 0.023 | 0.034 to 0.133 | 0.078 | 1.19 |  |
| mpc_blind | 32 | 0.042 | 0.022 | 0.025 to 0.066 | 0.042 | 0.35 |  |
| mpc | 32 | 0.070 | 0.024 | 0.036 to 0.111 | 0.070 | 1.00 |  |
| mpc_truth | 32 | 0.108 | 0.029 | 0.051 to 0.176 | 0.108 | 1.88 |  |

### month_2022-08: waypoints
split 2022-08, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 121,496 | 102,557 | 91,323 to 157,495 | 0.469 | 0.00 |  |
| greedy | 32 | 127,959 | 105,380 | 95,364 to 166,583 | 0.531 | -0.09 |  |
| fixed_plan | 32 | 107,314 | 91,584 | 80,461 to 138,647 | 0.573 | 0.20 |  |
| mpc_blind | 32 | 59,734 | 53,107 | 45,795 to 75,355 | 0.708 | 0.89 |  |
| mpc | 32 | 52,037 | 44,876 | 40,807 to 64,979 | 0.771 | 1.00 |  |
| mpc_truth | 32 | 40,059 | 30,864 | 30,735 to 51,046 | 0.875 | 1.17 |  |
| hindsight | 32 | 37,758 | 29,132 | 29,062 to 48,205 | 0.906 | 1.21 |  |

### month_2022-09: max_distance
split 2022-09, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 108,852 | 104,413 | 87,858 to 128,460 | 4305.293 | 0.00 |  |
| greedy | 32 | 105,555 | 94,491 | 84,563 to 126,240 | 4037.675 | -0.04 |  |
| fixed_plan | 32 | 203,772 | 209,097 | 179,243 to 225,934 | 7470.112 | 1.01 |  |
| mpc_blind | 32 | 201,923 | 202,547 | 176,120 to 225,790 | 7114.359 | 0.99 |  |
| mpc | 32 | 202,792 | 203,179 | 177,354 to 226,454 | 7164.106 | 1.00 |  |
| mpc_truth | 32 | 214,640 | 215,546 | 190,268 to 237,183 | 7756.208 | 1.13 |  |
| hindsight | 32 | 223,787 | 228,458 | 199,523 to 245,806 | 8516.765 | 1.22 |  |

### month_2022-09: reach
split 2022-09, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 87,636 | 83,548 | 72,499 to 104,062 | 0.156 | 0.00 |  |
| greedy | 32 | 91,800 | 82,825 | 74,389 to 111,851 | 0.156 | -0.09 |  |
| fixed_plan | 32 | 76,595 | 70,535 | 59,752 to 96,625 | 0.219 | 0.24 |  |
| mpc_blind | 32 | 42,641 | 39,298 | 33,721 to 52,807 | 0.406 | 0.97 |  |
| mpc | 32 | 41,262 | 37,478 | 32,470 to 51,396 | 0.438 | 1.00 |  |
| mpc_truth | 32 | 34,676 | 30,011 | 26,717 to 44,133 | 0.562 | 1.14 |  |
| hindsight | 32 | 32,249 | 26,475 | 24,702 to 41,329 | 0.656 | 1.19 |  |

### month_2022-09: station_keeping
split 2022-09

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.037 | 0.031 | 0.030 to 0.045 | 0.037 | 0.00 |  |
| greedy | 32 | 0.090 | 0.046 | 0.052 to 0.137 | 0.090 | 0.75 |  |
| mpc_blind | 32 | 0.052 | 0.037 | 0.037 to 0.069 | 0.052 | 0.20 |  |
| mpc | 32 | 0.109 | 0.058 | 0.065 to 0.158 | 0.109 | 1.00 |  |
| mpc_truth | 32 | 0.157 | 0.065 | 0.086 to 0.237 | 0.157 | 1.67 |  |

### month_2022-09: waypoints
split 2022-09, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 142,755 | 110,716 | 100,224 to 192,390 | 0.479 | 0.00 |  |
| greedy | 32 | 178,766 | 148,417 | 137,163 to 228,109 | 0.365 | -0.50 |  |
| fixed_plan | 32 | 109,655 | 72,335 | 71,416 to 155,299 | 0.656 | 0.46 |  |
| mpc_blind | 32 | 70,226 | 49,982 | 44,411 to 104,849 | 0.667 | 1.00 |  |
| mpc | 32 | 70,331 | 53,027 | 45,409 to 104,087 | 0.688 | 1.00 |  |
| mpc_truth | 32 | 46,466 | 29,171 | 28,989 to 74,943 | 0.854 | 1.33 |  |
| hindsight | 32 | 45,071 | 28,909 | 28,003 to 73,579 | 0.927 | 1.35 |  |

### month_2022-10: max_distance
split 2022-10, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 153,265 | 154,447 | 129,990 to 175,010 | 5758.577 | 0.00 |  |
| greedy | 32 | 152,229 | 151,492 | 126,784 to 176,436 | 5866.170 | -0.01 |  |
| fixed_plan | 32 | 232,990 | 247,743 | 203,624 to 258,354 | 8066.995 | 0.85 |  |
| mpc_blind | 32 | 247,922 | 259,047 | 221,830 to 271,293 | 8949.507 | 1.01 |  |
| mpc | 32 | 247,407 | 259,630 | 220,057 to 271,141 | 8889.105 | 1.00 |  |
| mpc_truth | 32 | 252,279 | 262,701 | 226,487 to 274,394 | 9002.237 | 1.05 |  |
| hindsight | 32 | 258,560 | 267,161 | 233,313 to 280,750 | 9706.374 | 1.12 |  |

### month_2022-10: reach
split 2022-10, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 88,324 | 79,646 | 66,795 to 113,141 | 0.344 | 0.00 |  |
| greedy | 32 | 91,546 | 83,869 | 70,673 to 115,426 | 0.281 | -0.08 |  |
| fixed_plan | 32 | 68,604 | 56,931 | 49,309 to 90,612 | 0.375 | 0.49 |  |
| mpc_blind | 32 | 48,216 | 32,033 | 32,594 to 66,811 | 0.531 | 1.00 |  |
| mpc | 32 | 48,412 | 31,172 | 32,531 to 67,417 | 0.531 | 1.00 |  |
| mpc_truth | 32 | 39,993 | 21,128 | 25,603 to 56,700 | 0.688 | 1.21 |  |
| hindsight | 32 | 37,131 | 19,312 | 23,566 to 53,334 | 0.719 | 1.28 |  |

### month_2022-10: station_keeping
split 2022-10

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.043 | 0.033 | 0.032 to 0.056 | 0.043 | 0.00 |  |
| greedy | 32 | 0.190 | 0.101 | 0.114 to 0.276 | 0.190 | 1.17 |  |
| mpc_blind | 32 | 0.114 | 0.058 | 0.070 to 0.160 | 0.114 | 0.56 |  |
| mpc | 32 | 0.169 | 0.117 | 0.113 to 0.228 | 0.169 | 1.00 |  |
| mpc_truth | 32 | 0.321 | 0.239 | 0.214 to 0.426 | 0.321 | 2.19 |  |

### month_2022-10: waypoints
split 2022-10, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 112,495 | 80,662 | 77,005 to 153,552 | 0.708 | 0.00 |  |
| greedy | 32 | 138,060 | 110,832 | 97,302 to 187,758 | 0.604 | -0.42 |  |
| fixed_plan | 32 | 88,843 | 61,075 | 58,017 to 125,621 | 0.708 | 0.39 |  |
| mpc_blind | 32 | 58,668 | 31,524 | 37,363 to 83,506 | 0.781 | 0.88 |  |
| mpc | 32 | 51,308 | 23,713 | 31,616 to 74,931 | 0.833 | 1.00 |  |
| mpc_truth | 32 | 29,553 | 17,698 | 19,225 to 42,697 | 0.938 | 1.36 |  |
| hindsight | 32 | 25,941 | 17,742 | 18,482 to 35,407 | 0.958 | 1.41 |  |

### month_2022-11: max_distance
split 2022-11, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 221,372 | 221,799 | 195,599 to 245,239 | 7503.365 | 0.00 |  |
| greedy | 32 | 216,286 | 226,518 | 185,198 to 244,009 | 7450.783 | -0.05 |  |
| fixed_plan | 32 | 308,761 | 312,554 | 284,008 to 330,768 | 10067.359 | 0.93 |  |
| mpc_blind | 32 | 313,668 | 315,688 | 287,861 to 336,358 | 10175.575 | 0.98 |  |
| mpc | 32 | 315,648 | 317,372 | 290,322 to 338,689 | 10294.173 | 1.00 |  |
| mpc_truth | 32 | 323,577 | 322,115 | 300,509 to 344,953 | 10517.433 | 1.08 |  |
| hindsight | 32 | 330,987 | 329,068 | 307,132 to 352,743 | 11186.577 | 1.16 |  |

### month_2022-11: reach
split 2022-11, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 125,896 | 127,460 | 98,170 to 156,417 | 0.219 | 0.00 |  |
| greedy | 32 | 122,003 | 116,163 | 90,798 to 156,093 | 0.312 | 0.07 |  |
| fixed_plan | 32 | 91,224 | 75,365 | 64,348 to 122,616 | 0.344 | 0.65 |  |
| mpc_blind | 32 | 70,777 | 53,896 | 48,457 to 96,311 | 0.438 | 1.04 |  |
| mpc | 32 | 72,813 | 57,375 | 50,200 to 98,666 | 0.406 | 1.00 |  |
| mpc_truth | 32 | 55,048 | 29,169 | 33,549 to 80,096 | 0.562 | 1.33 |  |
| hindsight | 32 | 51,911 | 26,001 | 31,513 to 75,966 | 0.625 | 1.39 |  |

### month_2022-11: station_keeping
split 2022-11

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.052 | 0.041 | 0.040 to 0.066 | 0.052 | 0.00 |  |
| greedy | 32 | 0.174 | 0.124 | 0.117 to 0.232 | 0.174 | 0.57 |  |
| mpc_blind | 32 | 0.131 | 0.098 | 0.093 to 0.172 | 0.131 | 0.37 |  |
| mpc | 32 | 0.266 | 0.204 | 0.185 to 0.346 | 0.266 | 1.00 |  |
| mpc_truth | 32 | 0.521 | 0.532 | 0.415 to 0.616 | 0.521 | 2.19 |  |

### month_2022-11: waypoints
split 2022-11, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 112,660 | 70,112 | 70,446 to 162,361 | 0.781 | 0.00 |  |
| greedy | 32 | 98,732 | 52,878 | 60,322 to 144,944 | 0.781 | 0.53 |  |
| fixed_plan | 32 | 128,812 | 65,778 | 74,179 to 190,509 | 0.802 | -0.62 |  |
| mpc_blind | 32 | 100,405 | 53,011 | 61,589 to 144,022 | 0.792 | 0.47 |  |
| mpc | 32 | 86,609 | 39,013 | 50,926 to 126,767 | 0.823 | 1.00 |  |
| mpc_truth | 32 | 21,698 | 9,947 | 11,650 to 35,594 | 0.948 | 3.49 |  |
| hindsight | 32 | 23,360 | 10,124 | 12,182 to 37,816 | 0.958 | 3.43 |  |

### month_2022-12: max_distance
split 2022-12, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 247,039 | 248,915 | 219,264 to 273,239 | 8619.899 | 0.00 |  |
| greedy | 32 | 238,517 | 242,217 | 212,050 to 262,574 | 8184.466 | -0.10 |  |
| fixed_plan | 32 | 312,861 | 312,141 | 284,130 to 339,159 | 10286.821 | 0.80 |  |
| mpc_blind | 32 | 327,813 | 328,302 | 300,786 to 352,783 | 10838.016 | 0.98 |  |
| mpc | 32 | 329,394 | 330,184 | 301,968 to 354,898 | 10961.841 | 1.00 |  |
| mpc_truth | 32 | 336,628 | 336,377 | 307,951 to 363,287 | 11325.240 | 1.09 |  |
| hindsight | 32 | 343,472 | 341,572 | 316,610 to 369,129 | 11959.096 | 1.17 |  |

### month_2022-12: reach
split 2022-12, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 146,651 | 155,965 | 114,000 to 182,398 | 0.250 | 0.00 |  |
| greedy | 32 | 150,980 | 160,280 | 120,558 to 182,487 | 0.156 | -0.07 |  |
| fixed_plan | 32 | 127,717 | 118,035 | 94,624 to 164,363 | 0.281 | 0.31 |  |
| mpc_blind | 32 | 89,344 | 71,340 | 61,810 to 120,261 | 0.406 | 0.93 |  |
| mpc | 32 | 84,926 | 62,080 | 56,731 to 116,356 | 0.469 | 1.00 |  |
| mpc_truth | 32 | 63,716 | 34,778 | 38,856 to 92,748 | 0.562 | 1.34 |  |
| hindsight | 32 | 57,952 | 27,104 | 33,921 to 85,699 | 0.656 | 1.44 |  |

### month_2022-12: station_keeping
split 2022-12

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.044 | 0.036 | 0.034 to 0.055 | 0.044 | 0.00 |  |
| greedy | 32 | 0.203 | 0.153 | 0.143 to 0.265 | 0.203 | 0.73 |  |
| mpc_blind | 32 | 0.144 | 0.121 | 0.103 to 0.185 | 0.144 | 0.46 |  |
| mpc | 32 | 0.262 | 0.223 | 0.186 to 0.337 | 0.262 | 1.00 |  |
| mpc_truth | 32 | 0.418 | 0.378 | 0.302 to 0.528 | 0.418 | 1.72 |  |

### month_2022-12: waypoints
split 2022-12, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 115,572 | 66,158 | 70,555 to 169,012 | 0.792 | 0.00 |  |
| greedy | 32 | 144,273 | 86,584 | 89,339 to 207,062 | 0.760 | -0.52 |  |
| fixed_plan | 32 | 108,549 | 61,815 | 64,822 to 160,969 | 0.792 | 0.13 |  |
| mpc_blind | 32 | 61,992 | 24,537 | 36,131 to 92,298 | 0.875 | 0.97 |  |
| mpc | 32 | 60,540 | 18,809 | 33,082 to 92,144 | 0.875 | 1.00 |  |
| mpc_truth | 32 | 26,912 | 10,899 | 13,996 to 44,143 | 0.948 | 1.61 |  |
| hindsight | 32 | 24,993 | 10,870 | 13,894 to 39,239 | 0.948 | 1.65 |  |

### physics: max_distance
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 99,946 | 83,047 | 77,287 to 124,051 | 3901.071 | 0.00 |  |
| greedy | 32 | 106,453 | 91,977 | 84,996 to 128,319 | 3817.515 | 0.10 |  |
| fixed_plan | 32 | 152,572 | 142,317 | 126,704 to 177,852 | 5515.213 | 0.78 |  |
| mpc_blind | 32 | 167,102 | 153,326 | 140,119 to 193,485 | 6284.225 | 0.99 |  |
| mpc | 32 | 167,521 | 155,063 | 140,463 to 194,288 | 6325.343 | 1.00 |  |
| mpc_truth | 32 | 173,662 | 160,030 | 146,755 to 200,762 | 6479.831 | 1.09 |  |
| hindsight | 32 | 176,611 | 162,013 | 149,286 to 204,311 | 6800.083 | 1.13 |  |
| ppo | 160 | 144,486 | 138,101 | 135,126 to 153,399 | 5334.393 | 0.66 | 144,070, 143,906, 145,598, 144,825, 144,029 |
| ppo_tuned | 160 | 150,814 | 143,444 | 140,400 to 160,589 | 5631.221 | 0.75 | 151,329, 148,331, 153,143, 151,135, 150,132 |

### physics: reach
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 88,625 | 88,069 | 72,576 to 106,125 | 0.188 | 0.00 |  |
| greedy | 32 | 107,547 | 109,425 | 91,777 to 124,160 | 0.062 | -0.53 |  |
| fixed_plan | 32 | 74,237 | 72,234 | 59,279 to 91,823 | 0.219 | 0.41 |  |
| mpc_blind | 32 | 50,335 | 43,071 | 38,001 to 64,295 | 0.438 | 1.08 |  |
| mpc | 32 | 53,117 | 47,730 | 41,061 to 67,163 | 0.375 | 1.00 |  |
| mpc_truth | 32 | 49,749 | 42,511 | 38,194 to 63,400 | 0.469 | 1.09 |  |
| hindsight | 32 | 45,632 | 41,448 | 35,966 to 56,711 | 0.438 | 1.21 |  |
| ppo | 160 | 71,536 | 62,055 | 64,032 to 79,829 | 0.256 | 0.48 | 73,610, 73,690, 67,909, 66,662, 75,809 |
| ppo_tuned | 160 | 53,831 | 47,759 | 48,144 to 59,758 | 0.412 | 0.98 | 53,516, 52,958, 55,567, 53,263, 53,850 |

### physics: station_keeping
split test

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.031 | 0.026 | 0.025 to 0.037 | 0.031 | 0.00 |  |
| greedy | 32 | 0.064 | 0.029 | 0.032 to 0.105 | 0.064 | 1.81 |  |
| mpc_blind | 32 | 0.035 | 0.029 | 0.027 to 0.047 | 0.035 | 0.24 |  |
| mpc | 32 | 0.049 | 0.029 | 0.029 to 0.077 | 0.049 | 1.00 |  |
| mpc_truth | 32 | 0.087 | 0.030 | 0.036 to 0.154 | 0.087 | 3.05 |  |

### physics: waypoints
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 145,058 | 145,086 | 118,653 to 174,174 | 0.438 | 0.00 |  |
| greedy | 32 | 187,820 | 177,551 | 149,550 to 231,521 | 0.365 | -0.56 |  |
| fixed_plan | 32 | 129,782 | 124,897 | 101,077 to 162,366 | 0.479 | 0.20 |  |
| mpc_blind | 32 | 69,472 | 60,411 | 52,988 to 89,434 | 0.708 | 0.99 |  |
| mpc | 32 | 68,430 | 58,475 | 51,606 to 88,423 | 0.719 | 1.00 |  |
| mpc_truth | 32 | 57,441 | 45,668 | 42,331 to 75,029 | 0.740 | 1.14 |  |
| hindsight | 32 | 52,163 | 43,176 | 40,359 to 65,699 | 0.823 | 1.21 |  |
| ppo | 160 | 90,884 | 72,404 | 79,347 to 103,393 | 0.640 | 0.71 | 99,782, 85,749, 89,479, 80,486, 98,922 |
| ppo_tuned | 160 | 68,173 | 57,782 | 60,946 to 75,429 | 0.688 | 1.00 | 68,674, 68,045, 66,896, 66,039, 71,211 |

### physics_season: max_distance
split season, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 253,123 | 263,264 | 226,746 to 276,777 | 8540.290 | 0.00 |  |
| greedy | 32 | 256,226 | 260,471 | 228,429 to 281,410 | 8661.479 | 0.04 |  |
| fixed_plan | 32 | 318,157 | 312,804 | 290,817 to 343,698 | 10510.552 | 0.87 |  |
| mpc_blind | 32 | 327,422 | 323,558 | 301,000 to 352,198 | 10791.421 | 1.00 |  |
| mpc | 32 | 327,554 | 324,802 | 300,737 to 352,425 | 10818.720 | 1.00 |  |
| mpc_truth | 32 | 335,454 | 329,592 | 310,055 to 358,979 | 11027.804 | 1.11 |  |
| hindsight | 32 | 336,832 | 332,991 | 311,400 to 361,232 | 11348.959 | 1.12 |  |
| ppo | 160 | 317,559 | 310,909 | 306,932 to 327,731 | 10300.288 | 0.87 | 318,135, 317,541, 316,168, 317,801, 318,150 |
| ppo_tuned | 160 | 318,126 | 311,408 | 307,338 to 328,453 | 10296.680 | 0.87 | 318,115, 318,128, 318,130, 318,128, 318,128 |

### physics_season: reach
split season, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 153,292 | 155,483 | 116,184 to 193,621 | 0.250 | 0.00 |  |
| greedy | 32 | 186,382 | 195,475 | 152,476 to 221,665 | 0.125 | -0.75 |  |
| fixed_plan | 32 | 134,822 | 124,551 | 98,300 to 175,906 | 0.281 | 0.42 |  |
| mpc_blind | 32 | 107,498 | 89,734 | 74,426 to 145,302 | 0.375 | 1.04 |  |
| mpc | 32 | 109,244 | 92,189 | 75,662 to 147,423 | 0.375 | 1.00 |  |
| mpc_truth | 32 | 101,489 | 81,377 | 69,291 to 137,291 | 0.406 | 1.18 |  |
| hindsight | 32 | 102,633 | 81,240 | 69,737 to 139,594 | 0.375 | 1.15 |  |
| ppo | 160 | 136,396 | 130,939 | 120,548 to 153,148 | 0.287 | 0.38 | 133,087, 133,561, 136,951, 135,679, 142,703 |
| ppo_tuned | 160 | 133,728 | 124,937 | 117,707 to 150,476 | 0.281 | 0.44 | 130,880, 131,774, 131,838, 136,501, 137,646 |

### physics_season: station_keeping
split season

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.066 | 0.054 | 0.050 to 0.084 | 0.066 | 0.00 |  |
| greedy | 32 | 0.150 | 0.099 | 0.097 to 0.204 | 0.150 | 0.79 |  |
| mpc_blind | 32 | 0.081 | 0.057 | 0.053 to 0.115 | 0.081 | 0.14 |  |
| mpc | 32 | 0.172 | 0.107 | 0.108 to 0.243 | 0.172 | 1.00 |  |
| mpc_truth | 32 | 0.243 | 0.157 | 0.155 to 0.333 | 0.243 | 1.67 |  |

### physics_season: waypoints
split season, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 154,512 | 83,844 | 87,872 to 241,591 | 0.750 | 0.00 |  |
| greedy | 32 | 241,619 | 223,401 | 178,460 to 315,390 | 0.615 | -5.45 |  |
| fixed_plan | 32 | 168,740 | 98,270 | 100,668 to 247,364 | 0.750 | -0.89 |  |
| mpc_blind | 32 | 95,350 | 31,629 | 49,271 to 152,528 | 0.823 | 3.70 |  |
| mpc | 32 | 138,536 | 60,911 | 73,921 to 219,996 | 0.760 | 1.00 |  |
| mpc_truth | 32 | 109,845 | 64,908 | 65,932 to 159,289 | 0.802 | 2.80 |  |
| hindsight | 32 | 131,683 | 73,773 | 78,064 to 195,418 | 0.771 | 1.43 |  |
| ppo | 160 | 143,411 | 85,105 | 117,467 to 170,723 | 0.742 | 0.69 | 126,374, 144,311, 152,269, 164,735, 129,368 |
| ppo_tuned | 160 | 133,151 | 67,540 | 106,566 to 161,149 | 0.765 | 1.34 | 120,588, 126,824, 120,032, 160,535, 137,777 |

### physics_train: max_distance
split train, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 74,688 | 71,040 | 61,691 to 87,697 | 2763.552 | 0.00 |  |
| greedy | 32 | 80,322 | 78,079 | 65,570 to 94,574 | 2837.980 | 0.09 |  |
| fixed_plan | 32 | 125,758 | 121,694 | 107,720 to 142,966 | 4573.034 | 0.78 |  |
| mpc_blind | 32 | 139,740 | 133,413 | 124,293 to 154,698 | 5116.077 | 1.00 |  |
| mpc | 32 | 140,006 | 134,233 | 124,551 to 154,913 | 5147.298 | 1.00 |  |
| mpc_truth | 32 | 141,544 | 137,482 | 125,352 to 157,189 | 5268.171 | 1.02 |  |
| hindsight | 32 | 149,823 | 148,162 | 134,885 to 163,949 | 5747.925 | 1.15 |  |
| ppo | 160 | 135,802 | 131,041 | 129,035 to 142,474 | 5013.142 | 0.94 | 133,937, 136,759, 136,093, 135,640, 136,578 |
| ppo_tuned | 160 | 138,422 | 134,750 | 131,799 to 144,950 | 5141.244 | 0.98 | 138,821, 138,363, 137,141, 138,348, 139,439 |

### physics_train: reach
split train, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 82,216 | 84,430 | 69,391 to 96,013 | 0.188 | 0.00 |  |
| greedy | 32 | 91,976 | 88,581 | 76,336 to 109,865 | 0.125 | -0.25 |  |
| fixed_plan | 32 | 72,546 | 68,271 | 59,539 to 87,269 | 0.188 | 0.25 |  |
| mpc_blind | 32 | 44,036 | 39,831 | 34,422 to 54,876 | 0.469 | 0.98 |  |
| mpc | 32 | 43,086 | 38,816 | 33,814 to 53,673 | 0.531 | 1.00 |  |
| mpc_truth | 32 | 38,996 | 32,851 | 30,497 to 48,970 | 0.594 | 1.10 |  |
| hindsight | 32 | 38,507 | 35,164 | 30,750 to 47,000 | 0.594 | 1.12 |  |
| ppo | 160 | 49,494 | 43,278 | 44,499 to 54,810 | 0.438 | 0.84 | 48,604, 50,826, 51,081, 48,370, 48,588 |
| ppo_tuned | 160 | 48,035 | 42,230 | 43,367 to 53,004 | 0.506 | 0.87 | 48,561, 48,187, 47,321, 47,738, 48,367 |

### physics_train: station_keeping
split train

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.065 | 0.049 | 0.047 to 0.087 | 0.065 | 0.00 |  |
| greedy | 32 | 0.162 | 0.089 | 0.094 to 0.240 | 0.162 | 0.79 |  |
| mpc_blind | 32 | 0.128 | 0.063 | 0.075 to 0.189 | 0.128 | 0.51 |  |
| mpc | 32 | 0.188 | 0.129 | 0.118 to 0.267 | 0.188 | 1.00 |  |
| mpc_truth | 32 | 0.259 | 0.163 | 0.165 to 0.357 | 0.259 | 1.58 |  |

### physics_train: waypoints
split train, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 146,840 | 144,677 | 120,759 to 175,750 | 0.313 | 0.00 |  |
| greedy | 32 | 176,808 | 163,847 | 141,318 to 218,862 | 0.281 | -0.33 |  |
| fixed_plan | 32 | 111,982 | 104,530 | 88,955 to 138,791 | 0.510 | 0.38 |  |
| mpc_blind | 32 | 55,862 | 47,930 | 43,719 to 70,189 | 0.708 | 0.99 |  |
| mpc | 32 | 54,990 | 49,638 | 44,117 to 67,158 | 0.719 | 1.00 |  |
| mpc_truth | 32 | 49,388 | 40,486 | 38,490 to 62,377 | 0.792 | 1.06 |  |
| hindsight | 32 | 49,368 | 44,213 | 39,776 to 60,675 | 0.750 | 1.06 |  |
| ppo | 160 | 64,083 | 56,187 | 57,636 to 70,705 | 0.704 | 0.90 | 61,932, 61,024, 68,361, 67,594, 61,503 |
| ppo_tuned | 160 | 59,108 | 49,427 | 52,942 to 65,725 | 0.742 | 0.96 | 59,652, 60,563, 58,330, 57,791, 59,203 |

### season: max_distance
split season, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 254,255 | 262,782 | 228,290 to 277,532 | 8547.468 | 0.00 |  |
| greedy | 32 | 253,698 | 259,688 | 226,036 to 278,593 | 8629.295 | -0.01 |  |
| fixed_plan | 32 | 328,633 | 322,483 | 302,100 to 353,430 | 10621.996 | 0.87 |  |
| mpc_blind | 32 | 338,638 | 333,306 | 312,095 to 362,824 | 11044.436 | 0.99 |  |
| mpc | 32 | 339,511 | 334,862 | 313,036 to 364,312 | 11064.423 | 1.00 |  |
| mpc_truth | 32 | 348,492 | 342,015 | 322,250 to 372,716 | 11007.193 | 1.11 |  |
| hindsight | 32 | 355,085 | 349,751 | 328,409 to 380,141 | 11795.598 | 1.18 |  |
| ppo | 160 | 321,376 | 313,402 | 310,607 to 331,887 | 10289.925 | 0.79 | 322,637, 319,929, 319,263, 322,303, 322,747 |
| ppo_tuned | 160 | 322,624 | 313,906 | 311,914 to 333,076 | 10307.184 | 0.80 | 322,626, 322,611, 322,617, 322,629, 322,635 |

### season: reach
split season, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 149,644 | 149,714 | 112,489 to 190,372 | 0.281 | 0.00 |  |
| greedy | 32 | 152,023 | 155,818 | 114,443 to 193,498 | 0.281 | -0.05 |  |
| fixed_plan | 32 | 129,898 | 123,670 | 95,264 to 168,210 | 0.312 | 0.43 |  |
| mpc_blind | 32 | 104,154 | 87,453 | 73,029 to 139,352 | 0.375 | 0.99 |  |
| mpc | 32 | 103,634 | 86,860 | 72,299 to 138,971 | 0.375 | 1.00 |  |
| mpc_truth | 32 | 81,744 | 55,519 | 53,678 to 113,514 | 0.469 | 1.48 |  |
| hindsight | 32 | 78,111 | 48,845 | 50,024 to 110,380 | 0.500 | 1.55 |  |
| ppo | 160 | 131,110 | 122,010 | 115,664 to 147,266 | 0.300 | 0.40 | 130,465, 128,309, 132,263, 126,155, 138,360 |
| ppo_tuned | 160 | 126,366 | 112,552 | 110,618 to 142,807 | 0.319 | 0.51 | 119,542, 125,684, 129,267, 128,948, 128,389 |

### season: station_keeping
split season

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.077 | 0.046 | 0.050 to 0.107 | 0.077 | 0.00 |  |
| greedy | 32 | 0.201 | 0.156 | 0.136 to 0.264 | 0.201 | 0.70 |  |
| mpc_blind | 32 | 0.117 | 0.079 | 0.078 to 0.161 | 0.117 | 0.22 |  |
| mpc | 32 | 0.254 | 0.172 | 0.166 to 0.343 | 0.254 | 1.00 |  |
| mpc_truth | 32 | 0.413 | 0.358 | 0.279 to 0.543 | 0.413 | 1.90 |  |
| qrdqn | 160 | 0.276 | 0.202 | 0.235 to 0.316 | 0.276 | 1.12 | 0.278, 0.262, 0.279, 0.273, 0.286 |

### season: waypoints
split season, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 94,388 | 36,313 | 52,653 to 140,515 | 0.833 | 0.00 |  |
| greedy | 32 | 172,330 | 138,239 | 115,243 to 234,718 | 0.698 | -1.79 |  |
| fixed_plan | 32 | 115,507 | 66,443 | 68,101 to 169,486 | 0.823 | -0.49 |  |
| mpc_blind | 32 | 57,595 | 12,856 | 28,734 to 90,852 | 0.885 | 0.85 |  |
| mpc | 32 | 50,907 | 12,014 | 24,437 to 81,931 | 0.896 | 1.00 |  |
| mpc_truth | 32 | 29,697 | 9,984 | 13,550 to 53,798 | 0.938 | 1.49 |  |
| hindsight | 32 | 26,641 | 9,984 | 12,138 to 47,527 | 0.948 | 1.56 |  |
| ppo | 160 | 102,908 | 51,289 | 84,061 to 122,852 | 0.773 | -0.20 | 97,237, 88,798, 105,977, 115,060, 107,467 |
| ppo_tuned | 160 | 93,809 | 41,462 | 75,907 to 112,321 | 0.798 | 0.01 | 83,076, 81,513, 84,849, 115,463, 104,144 |

### small_error: max_distance
split test, forecast error 0.64 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 101,151 | 83,862 | 78,425 to 125,253 | 3961.684 | 0.00 |  |
| greedy | 32 | 107,489 | 91,340 | 85,237 to 130,252 | 3990.442 | 0.07 |  |
| fixed_plan | 32 | 188,985 | 177,822 | 163,669 to 214,507 | 7406.980 | 0.97 |  |
| mpc_blind | 32 | 192,068 | 179,832 | 166,324 to 217,554 | 7426.436 | 1.00 |  |
| mpc | 32 | 192,088 | 180,095 | 166,448 to 217,559 | 7409.384 | 1.00 |  |
| mpc_truth | 32 | 191,085 | 180,084 | 165,854 to 216,056 | 7368.109 | 0.99 |  |
| hindsight | 32 | 200,143 | 188,219 | 175,456 to 224,247 | 8153.414 | 1.09 |  |
| ppo | 160 | 158,623 | 155,473 | 149,208 to 167,478 | 6032.260 | 0.63 | 159,484, 158,060, 157,851, 159,957, 157,761 |
| ppo_tuned | 160 | 163,204 | 158,161 | 153,166 to 172,915 | 6281.326 | 0.68 | 162,735, 162,306, 163,579, 161,959, 165,441 |

### small_error: reach
split test, forecast error 0.64 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 89,739 | 88,060 | 74,384 to 106,617 | 0.156 | 0.00 |  |
| greedy | 32 | 101,747 | 103,486 | 85,457 to 119,556 | 0.094 | -0.23 |  |
| fixed_plan | 32 | 43,471 | 37,039 | 33,079 to 55,093 | 0.500 | 0.90 |  |
| mpc_blind | 32 | 36,107 | 28,294 | 26,865 to 46,999 | 0.625 | 1.05 |  |
| mpc | 32 | 38,580 | 29,934 | 28,771 to 50,234 | 0.594 | 1.00 |  |
| mpc_truth | 32 | 34,707 | 27,682 | 26,062 to 45,291 | 0.594 | 1.08 |  |
| hindsight | 32 | 34,115 | 28,033 | 26,094 to 43,301 | 0.656 | 1.09 |  |
| ppo | 160 | 61,451 | 53,513 | 54,776 to 68,669 | 0.300 | 0.55 | 60,098, 70,491, 62,069, 56,773, 57,826 |
| ppo_tuned | 160 | 48,657 | 41,386 | 43,460 to 54,008 | 0.450 | 0.80 | 49,083, 48,642, 48,363, 48,710, 48,488 |

### small_error: waypoints
split test, forecast error 0.64 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 148,202 | 147,218 | 120,942 to 177,859 | 0.438 | 0.00 |  |
| greedy | 32 | 168,562 | 155,004 | 131,225 to 210,771 | 0.385 | -0.19 |  |
| fixed_plan | 32 | 67,190 | 57,136 | 48,859 to 88,591 | 0.719 | 0.75 |  |
| mpc_blind | 32 | 40,782 | 32,848 | 31,359 to 52,322 | 0.875 | 1.00 |  |
| mpc | 32 | 40,356 | 31,568 | 30,748 to 51,985 | 0.854 | 1.00 |  |
| mpc_truth | 32 | 38,542 | 29,047 | 29,229 to 50,240 | 0.885 | 1.02 |  |
| hindsight | 32 | 35,270 | 28,866 | 28,126 to 43,664 | 0.938 | 1.05 |  |
| ppo | 160 | 82,906 | 64,334 | 72,085 to 94,860 | 0.694 | 0.61 | 82,735, 81,392, 84,997, 75,068, 90,337 |
| ppo_tuned | 160 | 57,951 | 47,361 | 51,665 to 64,384 | 0.750 | 0.84 | 58,161, 57,073, 59,177, 57,131, 58,213 |

### small_error_shift: max_distance
split test, forecast error 0.64 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 158,473 | 154,851 | 149,137 to 167,260 | 6032.636 | 0.63 | 157,391, 158,600, 158,521, 158,758, 159,094 |
| ppo_tuned | 160 | 166,808 | 161,900 | 156,657 to 176,634 | 6443.832 | 0.72 | 167,913, 165,876, 169,049, 165,965, 165,234 |

### small_error_shift: reach
split test, forecast error 0.64 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 61,115 | 53,008 | 54,236 to 68,542 | 0.300 | 0.56 | 61,072, 69,632, 62,879, 55,701, 56,293 |
| ppo_tuned | 160 | 48,138 | 41,869 | 43,161 to 53,294 | 0.450 | 0.81 | 48,227, 47,948, 47,414, 48,879, 48,221 |

### small_error_shift: waypoints
split test, forecast error 0.64 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| ppo | 160 | 93,480 | 61,370 | 77,217 to 111,508 | 0.685 | 0.51 | 105,671, 92,021, 89,843, 88,822, 91,045 |
| ppo_tuned | 160 | 58,409 | 46,495 | 51,884 to 65,205 | 0.750 | 0.83 | 56,114, 55,904, 63,240, 59,030, 57,755 |

### step30: max_distance
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 592,477 | 492,531 | 459,464 to 733,682 | 3920.678 | 0.00 |  |
| greedy | 32 | 883,897 | 877,409 | 745,850 to 1,012,390 | 5467.979 | 0.60 |  |
| fixed_plan | 32 | 1,010,033 | 950,225 | 856,287 to 1,159,137 | 6314.729 | 0.86 |  |
| mpc_blind | 32 | 1,073,070 | 1,019,360 | 921,325 to 1,220,996 | 7061.496 | 1.00 |  |
| mpc | 32 | 1,075,266 | 1,020,718 | 918,829 to 1,225,220 | 7003.057 | 1.00 |  |
| mpc_truth | 32 | 1,140,098 | 1,072,640 | 980,788 to 1,294,584 | 7459.706 | 1.13 |  |
| hindsight | 32 | 1,165,288 | 1,096,414 | 1,007,124 to 1,321,723 | 7754.643 | 1.19 |  |

### step30: reach
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 528,951 | 525,573 | 434,227 to 632,354 | 0.188 | 0.00 |  |
| greedy | 32 | 400,858 | 382,922 | 321,771 to 490,074 | 0.250 | 0.54 |  |
| fixed_plan | 32 | 408,301 | 390,737 | 320,294 to 510,852 | 0.250 | 0.51 |  |
| mpc_blind | 32 | 304,701 | 269,186 | 235,803 to 385,420 | 0.406 | 0.95 |  |
| mpc | 32 | 292,130 | 246,123 | 223,598 to 371,476 | 0.438 | 1.00 |  |
| mpc_truth | 32 | 211,777 | 169,085 | 161,511 to 272,223 | 0.625 | 1.34 |  |
| hindsight | 32 | 211,796 | 175,055 | 163,452 to 268,481 | 0.594 | 1.34 |  |

### step30: station_keeping
split test

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.025 | 0.021 | 0.020 to 0.032 | 0.025 | 0.00 |  |
| greedy | 32 | 0.062 | 0.025 | 0.026 to 0.108 | 0.062 | 1.30 |  |
| mpc_blind | 32 | 0.037 | 0.024 | 0.022 to 0.056 | 0.037 | 0.40 |  |
| mpc | 32 | 0.054 | 0.025 | 0.023 to 0.095 | 0.054 | 1.00 |  |
| mpc_truth | 32 | 0.107 | 0.028 | 0.041 to 0.188 | 0.107 | 2.89 |  |

### step30: waypoints
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 861,353 | 855,866 | 707,444 to 1,031,280 | 0.448 | 0.00 |  |
| greedy | 32 | 516,420 | 463,314 | 398,549 to 653,884 | 0.615 | 0.64 |  |
| fixed_plan | 32 | 649,607 | 566,770 | 482,349 to 853,203 | 0.521 | 0.40 |  |
| mpc_blind | 32 | 333,696 | 272,174 | 255,854 to 423,015 | 0.760 | 0.99 |  |
| mpc | 32 | 326,331 | 268,600 | 250,318 to 413,480 | 0.771 | 1.00 |  |
| mpc_truth | 32 | 249,904 | 181,625 | 188,915 to 323,806 | 0.854 | 1.14 |  |
| hindsight | 32 | 228,101 | 181,205 | 179,646 to 287,573 | 0.917 | 1.18 |  |

### step60: max_distance
split test, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 297,749 | 247,417 | 231,140 to 368,726 | 3931.493 | 0.00 |  |
| greedy | 32 | 444,325 | 445,561 | 373,130 to 510,070 | 5566.141 | 0.61 |  |
| fixed_plan | 32 | 497,274 | 481,772 | 423,082 to 567,172 | 6262.369 | 0.83 |  |
| mpc_blind | 32 | 538,928 | 508,849 | 461,673 to 613,947 | 6974.782 | 1.00 |  |
| mpc | 32 | 538,361 | 508,331 | 460,747 to 613,551 | 7043.837 | 1.00 |  |
| mpc_truth | 32 | 571,099 | 538,073 | 492,458 to 647,842 | 7440.094 | 1.14 |  |
| hindsight | 32 | 581,891 | 549,281 | 504,271 to 657,563 | 7766.855 | 1.18 |  |

### step60: reach
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 264,549 | 262,519 | 216,877 to 316,330 | 0.188 | 0.00 |  |
| greedy | 32 | 207,966 | 194,095 | 166,685 to 256,367 | 0.188 | 0.48 |  |
| fixed_plan | 32 | 205,440 | 196,099 | 161,254 to 255,405 | 0.281 | 0.50 |  |
| mpc_blind | 32 | 156,919 | 132,195 | 120,646 to 199,623 | 0.406 | 0.92 |  |
| mpc | 32 | 147,113 | 123,779 | 112,184 to 187,946 | 0.438 | 1.00 |  |
| mpc_truth | 32 | 113,431 | 88,776 | 85,631 to 145,613 | 0.594 | 1.29 |  |
| hindsight | 32 | 106,503 | 88,575 | 82,199 to 135,712 | 0.625 | 1.35 |  |

### step60: station_keeping
split test

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.020 | 0.018 | 0.014 to 0.027 | 0.020 | 0.00 |  |
| greedy | 32 | 0.040 | 0.020 | 0.018 to 0.070 | 0.040 | 0.88 |  |
| mpc_blind | 32 | 0.024 | 0.018 | 0.015 to 0.034 | 0.024 | 0.18 |  |
| mpc | 32 | 0.042 | 0.018 | 0.016 to 0.079 | 0.042 | 1.00 |  |
| mpc_truth | 32 | 0.095 | 0.021 | 0.027 to 0.180 | 0.095 | 3.38 |  |

### step60: waypoints
split test, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 421,233 | 418,250 | 339,714 to 509,375 | 0.458 | 0.00 |  |
| greedy | 32 | 264,880 | 235,479 | 196,121 to 350,326 | 0.583 | 0.58 |  |
| fixed_plan | 32 | 341,594 | 294,470 | 249,037 to 450,577 | 0.552 | 0.29 |  |
| mpc_blind | 32 | 174,154 | 140,951 | 131,874 to 224,258 | 0.750 | 0.91 |  |
| mpc | 32 | 149,999 | 117,359 | 114,014 to 192,885 | 0.781 | 1.00 |  |
| mpc_truth | 32 | 123,371 | 89,806 | 92,899 to 160,008 | 0.854 | 1.10 |  |
| hindsight | 32 | 119,985 | 96,689 | 94,272 to 150,385 | 0.917 | 1.11 |  |

### train: max_distance
split train, forecast error 3.2 m/s

| controller | launches | summed distance from launch (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 74,623 | 70,193 | 61,443 to 87,718 | 2764.846 | 0.00 |  |
| greedy | 32 | 79,442 | 77,833 | 64,261 to 93,724 | 2770.617 | 0.06 |  |
| fixed_plan | 32 | 140,843 | 135,856 | 122,369 to 158,431 | 5266.543 | 0.88 |  |
| mpc_blind | 32 | 150,219 | 148,205 | 132,978 to 167,040 | 5609.381 | 1.00 |  |
| mpc | 32 | 150,187 | 148,356 | 132,987 to 166,815 | 5659.396 | 1.00 |  |
| mpc_truth | 32 | 157,486 | 156,600 | 141,014 to 172,895 | 5952.309 | 1.10 |  |
| hindsight | 32 | 168,510 | 169,178 | 152,242 to 183,327 | 6730.120 | 1.24 |  |
| ppo | 160 | 146,072 | 143,849 | 138,826 to 153,157 | 5461.821 | 0.95 | 142,749, 145,892, 148,498, 146,560, 146,659 |
| ppo_tuned | 160 | 150,350 | 147,590 | 143,499 to 156,939 | 5721.495 | 1.00 | 150,816, 150,894, 150,072, 149,346, 150,620 |

### train: reach
split train, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 80,795 | 83,913 | 68,550 to 93,949 | 0.156 | 0.00 |  |
| greedy | 32 | 94,562 | 91,938 | 79,753 to 111,157 | 0.125 | -0.31 |  |
| fixed_plan | 32 | 57,083 | 51,753 | 43,998 to 71,757 | 0.406 | 0.53 |  |
| mpc_blind | 32 | 38,623 | 35,114 | 30,783 to 47,518 | 0.531 | 0.94 |  |
| mpc | 32 | 36,131 | 29,968 | 27,923 to 45,376 | 0.656 | 1.00 |  |
| mpc_truth | 32 | 29,396 | 22,776 | 22,671 to 37,168 | 0.719 | 1.15 |  |
| hindsight | 32 | 26,705 | 20,067 | 20,636 to 33,801 | 0.781 | 1.21 |  |
| ppo | 160 | 47,793 | 42,271 | 42,962 to 52,683 | 0.487 | 0.74 | 46,368, 50,144, 47,334, 47,266, 47,852 |
| ppo_tuned | 160 | 44,468 | 38,222 | 39,981 to 49,033 | 0.562 | 0.81 | 44,067, 42,543, 44,675, 46,856, 44,197 |

### train: station_keeping
split train

| controller | launches | TWR50 mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 0.061 | 0.045 | 0.045 to 0.077 | 0.061 | 0.00 |  |
| greedy | 32 | 0.190 | 0.123 | 0.119 to 0.271 | 0.190 | 0.68 |  |
| mpc_blind | 32 | 0.127 | 0.067 | 0.077 to 0.184 | 0.127 | 0.35 |  |
| mpc | 32 | 0.251 | 0.195 | 0.171 to 0.333 | 0.251 | 1.00 |  |
| mpc_truth | 32 | 0.412 | 0.354 | 0.289 to 0.529 | 0.412 | 1.85 |  |
| qrdqn | 160 | 0.254 | 0.192 | 0.218 to 0.290 | 0.254 | 1.02 | 0.277, 0.245, 0.251, 0.249, 0.248 |

### train: waypoints
split train, forecast error 3.2 m/s

| controller | launches | cost (km) mean | IQM | 95% interval | task score | normalized | per policy seed |
|---|---|---|---|---|---|---|---|
| coast | 32 | 137,513 | 131,234 | 112,695 to 164,943 | 0.365 | 0.00 |  |
| greedy | 32 | 170,998 | 167,619 | 137,094 to 208,654 | 0.333 | -0.38 |  |
| fixed_plan | 32 | 89,084 | 80,514 | 67,855 to 113,245 | 0.563 | 0.55 |  |
| mpc_blind | 32 | 56,731 | 48,546 | 44,002 to 71,210 | 0.708 | 0.93 |  |
| mpc | 32 | 50,243 | 45,419 | 39,834 to 61,738 | 0.740 | 1.00 |  |
| mpc_truth | 32 | 37,294 | 28,965 | 29,128 to 47,121 | 0.906 | 1.15 |  |
| hindsight | 32 | 36,601 | 30,025 | 29,108 to 45,558 | 0.917 | 1.16 |  |
| ppo | 160 | 65,156 | 55,990 | 58,694 to 71,793 | 0.698 | 0.83 | 65,434, 62,895, 64,167, 70,801, 62,483 |
| ppo_tuned | 160 | 59,751 | 49,861 | 53,585 to 66,380 | 0.733 | 0.89 | 58,569, 59,635, 58,850, 60,351, 61,350 |
