# ggplot2 version of loss_compare_nirv_figs.py: two single-panel figures from the Landsat forest-loss
# comparison (loss_compare.py) for one loss window (default 2012-2022):
#   loss_compare_<tag>_by_nirv_<window>_ggplot.png / .pdf
#       share of mortality hectares (>= 25 NAIP dead trees) flagged by Hansen GFC or LCMS loss, by
#       summer-NIRv decile (x = decile median NIRv), one line per dead-tree bin
#   loss_compare_<tag>_low_nirv_<window>_ggplot.png / .pdf
#       share missed by both products by NIRv tercile, bars per dead-tree bin
#
# Inputs (same folder by default; written by loss_compare.py):
#   loss_compare_<tag>_by_nirv_windows.csv   trees, nirv_decile, nirv_median, product, window, hectares, share_flagged
#   loss_compare_<tag>_low_nirv_windows.csv  window, nirv_tercile, nirv_cut_low_med, nirv_cut_med_high, trees,
#                                            hectares, missed
# Needs ggplot2 (base R for data handling).
#
# Usage:  Rscript loss_compare_nirv_figs.R [folder] [tag] [window]
#         e.g. Rscript loss_compare_nirv_figs.R . OR_2022_forest1985 w10

library(ggplot2)

args   <- commandArgs(trailingOnly = TRUE)
folder <- if (length(args) >= 1) args[1] else "."
tag    <- if (length(args) >= 2) args[2] else "OR_2022_forest1985"
# ---- settings to tweak ---------------------------------------------------------------
window <- if (length(args) >= 3) args[3] else "w10"     # "w5" (2017-2022), "w10" (2012-2022), "all"
year   <- 2022
blues  <- c("#9ec5f0", "#2a78d6", "#0b3d7a")             # 25-49, 50-99, >=100 dead trees/ha
# ---------------------------------------------------------------------------------------
wl <- switch(window, w5 = sprintf("%d–%d", year - 5, year), w10 = sprintf("%d–%d", year - 10, year),
             all = sprintf("any year to %d", year))
wf <- switch(window, w5 = sprintf("%d_%d", year - 5, year), w10 = sprintf("%d_%d", year - 10, year),
             all = sprintf("all_to_%d", year))
title_tag <- gsub("_", " ", sub("_forest1985", " (1985-forest hectares)", tag))

theme_dv <- theme_minimal(base_size = 11) +
  theme(plot.background   = element_rect(fill = "#fcfcfb", colour = NA),
        panel.grid.minor  = element_blank(),
        panel.grid.major  = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line         = element_line(colour = "#6b6b66", linewidth = 0.3),
        axis.text         = element_text(colour = "#6b6b66"),
        legend.position   = "inside",
        plot.title        = element_text(colour = "#1f1f1d", size = 12),
        plot.subtitle     = element_text(colour = "#6b6b66", size = 8.5),
        plot.title.position = "plot")
save2 <- function(p, name) {
  f <- file.path(folder, name)
  ggsave(f, p, width = 7.5, height = 5, dpi = 200, bg = "#fcfcfb")
  ggsave(sub("\\.png$", ".pdf", f), p, width = 7.5, height = 5, bg = "#fcfcfb", device = cairo_pdf)
  message("wrote ", f)
}

# ---- 1. flagged share by NIRv decile ------------------------------------------------
bn <- read.csv(file.path(folder, sprintf("loss_compare_%s_by_nirv_windows.csv", tag)), fileEncoding = "UTF-8",
               check.names = FALSE)
bn <- bn[bn$product == "Either product" & bn$window == window, ]
bins <- unique(bn$trees)
bn$trees <- factor(bn$trees, levels = bins, labels = paste(bins, "dead trees/ha"))
p1 <- ggplot(bn, aes(nirv_median, share_flagged * 100, colour = trees)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2.8, stroke = 1.2, shape = 21, fill = NA, colour = "#fcfcfb") +
  geom_point(size = 2.3) +
  scale_colour_manual(values = blues, name = NULL) +
  scale_y_continuous(limits = c(0, 100), expand = expansion(mult = c(0, 0.02))) +
  labs(title = sprintf("Mortality hectares flagged by a loss product, %s", wl),
       subtitle = sprintf("%s; hectares with ≥ 25 NAIP dead trees in NIRv deciles\nflagged = Hansen GFC or LCMS loss on ≥ 5%% of the hectare", title_tag),
       x = "Peak-summer NIRv of the hectare (decile medians)", y = "Flagged by Hansen or LCMS loss (%)") +
  theme_dv + theme(legend.position.inside = c(0.2, 0.18))
save2(p1, sprintf("loss_compare_%s_by_nirv_%s_ggplot.png", tag, wf))

# ---- 2. missed rate by NIRv tercile -------------------------------------------------
ln <- read.csv(file.path(folder, sprintf("loss_compare_%s_low_nirv_windows.csv", tag)), fileEncoding = "UTF-8",
               check.names = FALSE)
ln <- ln[ln$window == window & !startsWith(ln$trees, "all"), ]
c1 <- ln$nirv_cut_low_med[1]; c2 <- ln$nirv_cut_med_high[1]
terc <- c("Low NIRv", "Medium NIRv", "High NIRv")
terc_lab <- c(sprintf("Low NIRv\n≤ %.3f", c1), sprintf("Medium NIRv\n%.3f–%.3f", c1, c2),
              sprintf("High NIRv\n> %.3f", c2))
ln$nirv_tercile <- factor(ln$nirv_tercile, levels = terc, labels = terc_lab)
bins <- unique(ln$trees)
ln$trees <- factor(ln$trees, levels = bins, labels = paste(bins, "dead trees/ha"))
p2 <- ggplot(ln, aes(nirv_tercile, missed * 100, fill = trees)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.72) +
  geom_text(aes(label = sprintf("%.0f%%", missed * 100)), position = position_dodge(width = 0.8),
            vjust = -0.5, size = 2.7, colour = "#1f1f1d") +
  scale_fill_manual(values = blues, name = NULL) +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
  labs(title = sprintf("Mortality missed by both loss products by NIRv tercile, loss %s", wl),
       subtitle = sprintf("%s; NIRv terciles of the hectares with ≥ 25 NAIP dead trees (peak-summer NIRv)\nmissed = no Hansen GFC or LCMS loss on ≥ 5%% of the hectare", title_tag),
       x = NULL, y = "Mortality hectares missed by both products (%)") +
  theme_dv + theme(panel.grid.major.x = element_blank(), legend.position.inside = c(0.18, 0.85))
save2(p2, sprintf("loss_compare_%s_low_nirv_%s_ggplot.png", tag, wf))
