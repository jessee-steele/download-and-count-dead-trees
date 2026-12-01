# ggplot2: distribution of the 2012 -> 2022 change in summer NIRv on Oregon 1-ha forest hectares (NLCD 1985 >= 0.5),
# all hectares (bars) and hectares with no dead trees in 2012 or 2022 (line, the noise reference), with the
# +-0.02 (dotted) and +-0.03 (dashed, default) stable-NIRv margins.
# Input: or_nirv_change_hist<tag>.csv from or_nirv_change_classes.py (bin_lo, bin_hi, hectares_all,
#   hectares_no_dead, share_all, share_no_dead; 0.005 bins from -0.2 to 0.2, values beyond in the end bins)
# Output beside the CSV: <csv name>_ggplot.png. Usage: Rscript or_nirv_change_hist.R [csv]
library(ggplot2)
args <- commandArgs(trailingOnly = TRUE)
csv  <- if (length(args) >= 1) args[1] else "or_nirv_change_hist_forest1985_summer_m0p03.csv"
h    <- read.csv(csv)
out  <- file.path(dirname(normalizePath(csv)), sub("\\.csv$", "_ggplot.png", basename(csv)))
margins <- c(0.02, 0.03)                       # dotted, dashed
h$mid <- (h$bin_lo + h$bin_hi) / 2
n_all <- sum(h$hectares_all); n_q <- sum(h$hectares_no_dead)
lab_all <- sprintf("All forest hectares (%.2f M)", n_all / 1e6)
lab_q   <- sprintf("No dead trees in 2012 or 2022 (%.2f M)", n_q / 1e6)
step <- rbind(data.frame(x = h$bin_lo, y = 100 * h$share_no_dead),
              data.frame(x = max(h$bin_hi), y = 100 * tail(h$share_no_dead, 1)))
ymax <- max(100 * c(h$share_all, h$share_no_dead))
vl <- data.frame(x = c(-margins, margins), m = rep(margins, 2))
p <- ggplot() +
  geom_col(data = h, aes(mid, 100 * share_all, fill = lab_all), width = 0.005, alpha = 0.6) +
  geom_step(data = step, aes(x, y, colour = lab_q), linewidth = 0.6) +
  geom_vline(data = vl, aes(xintercept = x, linetype = factor(m)), colour = "#e07b28", linewidth = 0.5) +
  annotate("text", x = c(-margins[1] - 0.002, margins[2] + 0.002), y = ymax * 0.97,
           label = sprintf("±%g", margins), hjust = c(1, 0), colour = "#e07b28", size = 3) +
  scale_fill_manual(values = "#2a78d6", name = NULL) +
  scale_colour_manual(values = "#1f1f1d", name = NULL) +
  scale_linetype_manual(values = c("dotted", "dashed"), guide = "none") +
  scale_x_continuous(limits = c(-0.2, 0.2), breaks = seq(-0.2, 0.2, 0.05), expand = c(0, 0)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(title = "OR: change in summer NIRv 2012–2022, 1-ha forest hectares",
       subtitle = "Jul–Aug median NIRv; NLCD 1985 forest ≥ 0.5; values beyond ±0.2 in the end bins",
       x = "Change in summer NIRv, 2012 → 2022", y = "Share of hectares (%) per 0.005 bin") +
  theme_minimal(base_size = 10) +
  theme(plot.background = element_rect(fill = "#fcfcfb", colour = NA), panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line = element_line(colour = "#6b6b66", linewidth = 0.3), axis.text = element_text(colour = "#6b6b66"),
        plot.title = element_text(colour = "#1f1f1d", size = 12), plot.subtitle = element_text(colour = "#6b6b66", size = 8.5),
        plot.title.position = "plot", legend.position = c(0.02, 0.98), legend.justification = c(0, 1),
        legend.spacing.y = unit(0, "pt"))
ggsave(out, p, width = 7, height = 4.2, dpi = 200, bg = "#fcfcfb")
message("wrote ", out)
