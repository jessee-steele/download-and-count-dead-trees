# =====================================================================================================
# Figure: how forest hectares and dead trees are distributed across dead-tree bins (all western states).
# Paired horizontal bars per bin: share of forested hectares vs share of all dead trees; row labels give
# hectares and dead trees in the bin; a divider marks the mortality bins (>= 25 dead trees/ha).
#
# Run in RStudio or:  Rscript fig_dead_tree_distribution.R
# Needs: ggplot2. On Rivanna:  module load gcc/11.4.0 openmpi/4.1.4 R/4.5.0
#
# Data: west_tree_totals.csv from analysis/loss_compare_low_bin.py (season, trees, hectares, dead_trees,
#   pct_forest_hectares, pct_dead_trees). Cells: inside the state, fully imaged, water + NLCD 1985 forest masked.
# =====================================================================================================

library(ggplot2)

# =====================================================================================================
# SECTION 1 - SETTINGS
# =====================================================================================================
season   <- "may_aug"                 # "may_aug": only hectares flown May 1-Aug 31; "all": every hectare
data_dir <- file.path("/scratch/rxv7nr/naip_pc/_analysis/loss_compare/west", if (season == "may_aug") "season_may_aug" else "")
csv_file <- file.path(data_dir, "west_tree_totals.csv")
out_file <- file.path(data_dir, "fig_dead_tree_distribution.png")
fig_w <- 6; fig_h <- 5; dpi <- 300

bins       <- c("0", "1–4", "5–9", "10–24", "25–49", "50–99", "≥100")   # top -> bottom
mort_from  <- "25–49"                 # first mortality bin (divider drawn above it); NULL = no divider
measures   <- c(pct_forest_hectares = "Forested area", pct_dead_trees = "Dead trees")
cols       <- c("Forested area" = "#a8a7a1", "Dead trees" = "#2a78d6")
bar_width  <- 0.78
value_size <- 2.7                     # % labels at the bar ends
show_counts <- TRUE                   # hectares and dead trees under each bin name
legend_pos <- c(0.98, 0.60)           # inside the panel (x, y in 0-1; anchored at the legend's top-right)

title    <- "Where the dead trees are"
subtitle <- paste0("Share of forested hectares and of all dead trees, by dead trees per hectare\n",
                   "All western states; NLCD 1985 forest; ",
                   if (season == "may_aug") "NAIP flown May 1–Aug 31" else "all NAIP flight dates")

base_size <- 10; font <- ""
col_ink <- "#1f1f1d"; col_muted <- "#6b6b66"; col_grid <- "#e4e3df"; col_bg <- "#fcfcfb"

# =====================================================================================================
# SECTION 2 - DATA
# =====================================================================================================
t <- read.csv(csv_file, fileEncoding = "UTF-8", check.names = FALSE)
t <- t[t$trees %in% bins, ]
mil <- function(x) ifelse(x >= 1e6, sprintf("%.1f M", x / 1e6), sprintf("%.0f k", x / 1e3))
t$row <- if (show_counts) {
  sprintf("%s dead trees/ha\n%s ha · %s trees", t$trees, mil(t$hectares), ifelse(t$dead_trees > 0, mil(t$dead_trees), "0"))
} else paste(t$trees, "dead trees/ha")
t$row <- factor(t$row, levels = rev(t$row[match(bins, t$trees)]))
long <- do.call(rbind, lapply(names(measures), function(k)
  data.frame(row = t$row, measure = measures[[k]], pct = t[[k]])))
long$measure <- factor(long$measure, levels = rev(measures))      # first measure drawn on top
xmax <- max(long$pct) * 1.15

# mortality-bin totals for the divider note
note <- NULL
if (!is.null(mort_from)) {
  mb <- t$trees %in% bins[match(mort_from, bins):length(bins)]
  div_y <- length(bins) - match(mort_from, bins) + 1.5
  note <- sprintf("≥ 25 dead trees/ha:\n%.1f%% of forested area\n%.0f%% of dead trees",
                  sum(t$pct_forest_hectares[mb]), sum(t$pct_dead_trees[mb]))
}

# =====================================================================================================
# SECTION 3 - PLOT
# =====================================================================================================
p <- ggplot(long, aes(pct, row, fill = measure)) +
  geom_col(position = position_dodge(width = bar_width), width = bar_width * 0.92, colour = col_bg, linewidth = 0.4) +
  geom_text(aes(label = sprintf("%.1f%%", pct)), position = position_dodge(width = bar_width),
            hjust = -0.15, size = value_size, colour = col_ink, family = font) +
  scale_fill_manual(values = cols, breaks = measures, name = NULL) +
  scale_x_continuous(limits = c(0, xmax), expand = expansion(mult = c(0, 0)),
                     labels = function(x) paste0(x, "%")) +
  labs(title = title, subtitle = subtitle, x = "Share of the total (%)", y = NULL) +
  theme_minimal(base_size = base_size, base_family = font) +
  theme(plot.background  = element_rect(fill = col_bg, colour = NA),
        panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(),
        panel.grid.major.x = element_line(colour = col_grid, linewidth = 0.3),
        axis.text.y      = element_text(colour = col_ink, size = base_size - 2, lineheight = 0.95, hjust = 1),
        axis.text.x      = element_text(colour = col_muted),
        axis.title.x     = element_text(colour = col_ink),
        legend.position  = "inside", legend.position.inside = legend_pos, legend.justification = c(1, 1),
        legend.text      = element_text(colour = col_ink, size = base_size - 1.5),
        legend.key.size  = unit(0.8, "lines"),
        plot.title       = element_text(colour = col_ink, size = base_size + 2),
        plot.subtitle    = element_text(colour = col_muted, size = base_size - 1.5),
        plot.title.position = "plot")
if (!is.null(note))
  p <- p + geom_hline(yintercept = div_y, colour = col_muted, linewidth = 0.3, linetype = "22") +
    annotate("text", x = xmax, y = div_y, label = note, hjust = 1, vjust = 1.25, size = 2.6, lineheight = 0.95,
             colour = col_muted, family = font)

if (interactive()) print(p)
ggsave(out_file, p, width = fig_w, height = fig_h, dpi = dpi, bg = col_bg)
message("wrote ", out_file)
