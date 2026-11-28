# ggplot2 versions of the multi-state Landsat forest-loss comparison figures (loss_compare_west.py).
# Inputs (same folder by default), written by loss_compare_west.py:
#   west_by_trees.csv   state, year, trees, product, window, hectares, flagged, share_flagged
#   west_deciles.csv    state, index, scheme, window, product, trees, decile, index_median, hectares, share_flagged
#   west_terciles.csv   state, index, scheme, window, trees, tercile, cut_low_med, cut_med_high, hectares, missed
# Outputs beside the CSVs (png + pdf):
#   west_by_trees_ggplot                    flagged share by dead-tree bin, one panel per state (+ All states)
#   west_deciles_<index>_<scheme>_ggplot    flagged share by greenness decile, lines per dead-tree bin
#   west_terciles_<index>_<scheme>_ggplot   missed rate by greenness tercile, bars per dead-tree bin
# index = nirv | savi; scheme = state (quantiles within each state) | west (fixed pooled cut-points).
# Needs ggplot2 (base R for data handling).
#
# Usage:  Rscript loss_compare_west.R [folder] [window]      window: w10 (default, Y-10..Y), w5, all

library(ggplot2)

args   <- commandArgs(trailingOnly = TRUE)
folder <- if (length(args) >= 1) args[1] else "."
# ---- settings to tweak ---------------------------------------------------------------
window <- if (length(args) >= 2) args[2] else "w10"
wname  <- c(w5 = "Y−5 to Y", w10 = "Y−10 to Y", all = "any year to Y")[[window]]
blues  <- c("#9ec5f0", "#2a78d6", "#0b3d7a")                     # 25-49, 50-99, >=100 dead trees/ha
pcol   <- c(hansen = "#2a78d6", lcms = "#e07b28", stress = "#1a9e77", either = "#1f1f1d")
pname  <- c(hansen = "Hansen GFC loss", lcms = "LCMS any loss", stress = "LCMS insect/disease/drought",
            either = "Either product")
ncol_facets <- 4
# ---------------------------------------------------------------------------------------
rd <- function(f) read.csv(file.path(folder, f), fileEncoding = "UTF-8", check.names = FALSE)
theme_dv <- theme_minimal(base_size = 10) +
  theme(plot.background   = element_rect(fill = "#fcfcfb", colour = NA),
        panel.grid.minor  = element_blank(),
        panel.grid.major  = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line         = element_line(colour = "#6b6b66", linewidth = 0.3),
        axis.text         = element_text(colour = "#6b6b66", size = 7.5),
        strip.text        = element_text(hjust = 0, face = "bold", colour = "#1f1f1d"),
        legend.position   = "bottom",
        plot.title        = element_text(colour = "#1f1f1d", size = 12),
        plot.subtitle     = element_text(colour = "#6b6b66", size = 8.5),
        plot.title.position = "plot")
save2 <- function(p, name, n_panels) {
  h <- 2.6 * ceiling(n_panels / ncol_facets) + 1.6
  f <- file.path(folder, paste0(name, "_ggplot.png"))
  ggsave(f, p, width = 13, height = h, dpi = 180, bg = "#fcfcfb")
  ggsave(sub("\\.png$", ".pdf", f), p, width = 13, height = h, bg = "#fcfcfb", device = cairo_pdf)
  message("wrote ", f)
}
panel_order <- function(s) { u <- unique(s); c(sort(setdiff(u, "All states")), intersect(u, "All states")) }

# ---- 1. flagged share by dead-tree bin -------------------------------------------------
bt <- rd("west_by_trees.csv")
bt <- bt[bt$window == window, ]
bins <- c("0", "1–4", "5–9", "10–24", "25–49", "50–99", "≥100")
bt$trees   <- factor(bt$trees, levels = bins)
bt$panel   <- factor(ifelse(bt$year > 0, paste(bt$state, bt$year), bt$state),
                     levels = unique(ifelse(bt$year > 0, paste(bt$state, bt$year), bt$state)[order(bt$state == "All states", bt$state)]))
bt$product <- factor(bt$product, levels = names(pname))
p1 <- ggplot(bt, aes(trees, share_flagged * 100, colour = product, group = product)) +
  geom_line(aes(linewidth = product == "either")) + geom_point(size = 1.6) +
  facet_wrap(~ panel, ncol = ncol_facets) +
  scale_colour_manual(values = pcol, labels = pname, name = NULL) +
  scale_linewidth_manual(values = c(`TRUE` = 1.2, `FALSE` = 0.7), guide = "none") +
  scale_y_continuous(limits = c(0, 100)) +
  labs(title = sprintf("Share of hectares where Landsat loss products map loss, by NAIP dead-tree count (loss %s)", wname),
       subtitle = "Flagged = loss on ≥ 5% of the hectare; Y = the state's NAIP year; water- and 1985-forest-masked merged map",
       x = "Dead trees per hectare", y = "Hectares flagged (%)") + theme_dv
save2(p1, "west_by_trees", length(unique(bt$panel)))

# ---- 2 and 3. greenness deciles and terciles ---------------------------------------------
dec <- rd("west_deciles.csv"); ter <- rd("west_terciles.csv")
for (ix in unique(dec$index)) for (sc in c("state", "west")) {
  sch <- if (sc == "state") "within each state" else "fixed, all states pooled"
  q <- dec[dec$index == ix & dec$scheme == sc & dec$window == window & dec$product == "either", ]
  q$state <- factor(q$state, levels = panel_order(q$state))
  q$trees <- factor(q$trees, levels = unique(q$trees), labels = paste(unique(q$trees), "dead trees/ha"))
  p2 <- ggplot(q, aes(index_median, share_flagged * 100, colour = trees)) +
    geom_line(linewidth = 0.9) + geom_point(size = 1.6) +
    facet_wrap(~ state, ncol = ncol_facets, scales = "free_x") +
    scale_colour_manual(values = blues, name = NULL) + scale_y_continuous(limits = c(0, 100)) +
    labs(title = sprintf("Mortality hectares flagged by a loss product by %s (loss %s)", ix, wname),
         subtitle = sprintf("Hectares with ≥ 25 NAIP dead trees; %s deciles %s; flagged = Hansen GFC or LCMS loss on ≥ 5%% of the hectare", ix, sch),
         x = sprintf("Peak-summer %s (decile medians)", ix), y = "Flagged by Hansen or LCMS (%)") + theme_dv
  save2(p2, sprintf("west_deciles_%s_%s", tolower(ix), sc), length(levels(q$state)))

  t <- ter[ter$index == ix & ter$scheme == sc & ter$window == window & !startsWith(ter$trees, "all"), ]
  t$state   <- factor(t$state, levels = panel_order(t$state))
  t$tercile <- factor(t$tercile, levels = c("Low", "Medium", "High"))
  t$trees   <- factor(t$trees, levels = unique(t$trees), labels = paste(unique(t$trees), "dead trees/ha"))
  p3 <- ggplot(t, aes(tercile, missed * 100, fill = trees)) +
    geom_col(position = position_dodge(width = 0.8), width = 0.72) +
    facet_wrap(~ state, ncol = ncol_facets) +
    scale_fill_manual(values = blues, name = NULL) +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.05))) +
    labs(title = sprintf("Mortality missed by both loss products by %s tercile (loss %s)", ix, wname),
         subtitle = sprintf("Hectares with ≥ 25 NAIP dead trees; %s terciles %s (cut-points in west_terciles.csv)", ix, sch),
         x = NULL, y = "Missed by both products (%)") +
    theme_dv + theme(panel.grid.major.x = element_blank())
  save2(p3, sprintf("west_terciles_%s_%s", tolower(ix), sc), length(levels(t$state)))
}
