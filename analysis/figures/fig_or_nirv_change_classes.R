# =====================================================================================================
# Figure: Oregon dead trees per hectare by NAIP year, split by NIRv change 2012 -> 2022 (three stacked
# panels) and by dead-tree change 2012 -> 2022 (lines). Editable version.
#
# Run in RStudio (source or line by line) or:  Rscript fig_or_nirv_change_classes.R
# Needs: ggplot2 (R 4.x). On Rivanna:  module load gcc/11.4.0 openmpi/4.1.4 R/4.5.0
#
# Data: CSV written by analysis/or_nirv_change_classes.py, one row per NIRv class x dead-tree group x year:
#   nirv_class   "Stable NIRv" / "Decreased NIRv" / "Increased NIRv"
#   group        "All hectares" / "Dead trees increased (...)" / "Dead trees stable (...)" / "Dead trees decreased (...)"
#   year         2012, 2014, 2016, 2020, 2022
#   hectares     hectares in the class x group
#   mean, median, std, p10, p25, p75, p90   dead trees per hectare across those hectares, in that year
#   nirv_band, forest_min, nirv_margin, tree_rule, tree_rule_label   settings of the run
# Methods: analysis/METHODS_dead_tree_change.md (dead-tree change rule), NIRV_CHANGE_MARGIN.md (NIRv margin).
#
# Everything you are likely to change is in SECTION 1. Sections 2-4 should not need edits.
# =====================================================================================================

library(ggplot2)

# =====================================================================================================
# SECTION 1 - SETTINGS
# =====================================================================================================

# ---- files ------------------------------------------------------------------------------------------
data_dir <- "/scratch/rxv7nr/naip_pc/_analysis/or_timeseries"
csv_file <- file.path(data_dir, "or_nirv_change_classes_forest1985_summer_m0p03_tmodel.csv")  # noise rule
# csv_file <- file.path(data_dir, "or_nirv_change_classes_forest1985_summer_m0p03.csv")      # fixed +-5
out_file <- file.path(data_dir, "fig_or_nirv_change_classes.png")   # .png, .pdf, .svg or .tiff
fig_w    <- 6                         # inches
fig_h    <- 10                        # inches
dpi      <- 300

# ---- what to plot -----------------------------------------------------------------------------------
stat_col <- "mean"                    # "mean" or "median" (column of the CSV plotted on the y axis)
panels   <- c("Stable NIRv", "Decreased NIRv", "Increased NIRv")   # order top -> bottom; drop one to hide it
show_all <- TRUE                      # draw the "All hectares" line

# ---- panel headers (inside each panel) --------------------------------------------------------------
# {m} is replaced with the NIRv margin from the CSV (e.g. 0.03)
panel_titles <- c("Stable NIRv"    = "Stable NIRv (change within ±{m})",
                  "Decreased NIRv" = "Decreased NIRv (change < −{m})",
                  "Increased NIRv" = "Increased NIRv (change > +{m})")
header_x    <- 2017                   # x position (year) of the header centre
header_size <- 3.2                    # text size (mm; ~ 9 pt)
headroom    <- 0.20                   # extra space above the data for the header (share of the y range)

# ---- lines: one entry per dead-tree group -----------------------------------------------------------
# key = how the group name in the CSV starts
line_names  <- c("All"                  = "All",
                 "Dead trees increased" = "Dead trees increased",
                 "Dead trees stable"    = "Dead trees stable",
                 "Dead trees decreased" = "Dead trees decreased")
line_cols   <- c("All"                  = "#1f1f1d",   # near-black
                 "Dead trees increased" = "#c8322b",   # red
                 "Dead trees stable"    = "#8a8a85",   # grey
                 "Dead trees decreased" = "#2a78d6")   # blue
line_alpha  <- c("All" = 1, "Dead trees increased" = 0.45, "Dead trees stable" = 0.45, "Dead trees decreased" = 0.45)
line_width  <- c("All" = 1.5, "Dead trees increased" = 1.0, "Dead trees stable" = 1.0, "Dead trees decreased" = 1.0)
draw_order  <- c("Dead trees stable", "Dead trees decreased", "Dead trees increased", "All")  # last = on top
point_size  <- 2.0                    # coloured dot
ring_size   <- 2.6                    # white ring around the dot (set equal to point_size to remove)
ring_col    <- "#fcfcfb"

# ---- end-of-line labels -----------------------------------------------------------------------------
show_end_labels <- TRUE
# {name} line name, {ha} hectares, {pct} share (groups: % of the panel; All: % of all hectares)
end_label_fmt   <- "{name}\n{ha} ha ({pct}%)"
end_label_size  <- 2.5
end_label_gap   <- 0.10               # minimum vertical spacing between labels (share of the y range)
end_label_nudge <- 0.4                # years to the right of the last point
x_right_space   <- 0.50               # extra room on the right for the labels (share of the x range)

# ---- axes -------------------------------------------------------------------------------------------
same_y      <- TRUE                   # TRUE: one y scale for all panels; FALSE: each panel its own
y_max       <- NA                     # e.g. 100 to fix the top of the y axis; NA = automatic
y_breaks    <- waiver()               # e.g. seq(0, 100, 25); waiver() = automatic
x_hide_2014 <- TRUE                   # blank the 2014 tick label (crowded next to 2012 / 2016)
x_title     <- "NAIP year"
y_title     <- "Mean dead trees per hectare"

# ---- titles -----------------------------------------------------------------------------------------
title    <- "OR: dead trees on hectares by NIRv change 2012–2022"
subtitle <- paste0("Peak-summer (Jul–Aug median) NIRv; hectares with NLCD 1985 forest ≥ 0.5\n",
                   "Lines: dead-tree change 2012→2022 (beyond the 95% noise range, count-dependent)\n",
                   "Labels: hectares (% of panel; All: % of all hectares)")
# title <- NULL; subtitle <- NULL    # uncomment to drop them (e.g. for a journal figure with a caption)

# ---- look -------------------------------------------------------------------------------------------
base_size  <- 10
font       <- ""                      # e.g. "Helvetica", "Arial"; "" = default
col_ink    <- "#1f1f1d"               # text
col_muted  <- "#6b6b66"               # axis text, subtitle
col_grid   <- "#e4e3df"
col_bg     <- "#fcfcfb"               # background ("white" for print)
panel_gap  <- 0.9                     # space between panels (lines)

# =====================================================================================================
# SECTION 2 - DATA
# =====================================================================================================
d <- read.csv(csv_file, fileEncoding = "UTF-8", check.names = FALSE)
d$value <- d[[stat_col]]
key_of  <- function(g) ifelse(grepl("^All", g), "All", sub(" \\(.*$", "", g))     # CSV group -> settings key
d$key   <- key_of(d$group)
if (!show_all) d <- d[d$key != "All", ]
d <- d[d$nirv_class %in% panels, ]
d$panel <- factor(d$nirv_class, levels = panels)
d$key   <- factor(d$key, levels = draw_order)
d <- d[order(d$key), ]
years <- sort(unique(d$year))
m <- format(d$nirv_margin[1])

# shares: groups as % of their NIRv class; All as % of all hectares (first year; hectares are the same every year)
all_rows <- read.csv(csv_file, fileEncoding = "UTF-8", check.names = FALSE)
all_rows <- all_rows[grepl("^All", all_rows$group) & all_rows$year == min(all_rows$year), ]
cls_tot  <- setNames(all_rows$hectares, all_rows$nirv_class)
d$pct    <- ifelse(d$key == "All", 100 * d$hectares / sum(all_rows$hectares), 100 * d$hectares / cls_tot[d$nirv_class])

# =====================================================================================================
# SECTION 3 - LABELS
# =====================================================================================================
heads <- data.frame(panel = factor(panels, levels = panels),
                    lab = gsub("{m}", m, panel_titles[panels], fixed = TRUE))

ends <- d[d$year == max(years), ]
ends$lab <- mapply(function(k, ha, pct) {
  s <- gsub("{name}", line_names[[k]], end_label_fmt, fixed = TRUE)
  s <- gsub("{ha}", format(ha, big.mark = ",", trim = TRUE), s, fixed = TRUE)
  gsub("{pct}", sprintf("%.0f", pct), s, fixed = TRUE)
}, as.character(ends$key), ends$hectares, ends$pct)
yr  <- if (is.na(y_max)) max(d$value, na.rm = TRUE) else y_max
gap <- yr * end_label_gap
ends <- do.call(rbind, lapply(split(ends, ends$panel, drop = TRUE), function(e) {   # spread labels upwards
  e <- e[order(e$value), ]; e$ylab <- e$value
  for (k in seq_len(nrow(e))[-1]) e$ylab[k] <- max(e$ylab[k], e$ylab[k - 1] + gap)
  e
}))

# =====================================================================================================
# SECTION 4 - PLOT
# =====================================================================================================
p <- ggplot(d, aes(year, value, colour = key, group = key)) +
  geom_line(aes(alpha = key, linewidth = key)) +
  geom_point(size = ring_size, stroke = 1.2, shape = 21, fill = NA, colour = ring_col) +
  geom_point(aes(alpha = key), size = point_size) +
  geom_text(data = heads, aes(x = header_x, y = Inf, label = lab), inherit.aes = FALSE,
            hjust = 0.5, vjust = 1.4, size = header_size, fontface = "bold", colour = col_ink, family = font) +
  facet_wrap(~ panel, ncol = 1, scales = if (same_y) "fixed" else "free_y") +
  coord_cartesian(clip = "off") +
  scale_colour_manual(values = line_cols, guide = "none") +
  scale_alpha_manual(values = line_alpha, guide = "none") +
  scale_linewidth_manual(values = line_width, guide = "none") +
  scale_x_continuous(breaks = years, labels = if (x_hide_2014) ifelse(years == 2014, "", years) else years,
                     expand = expansion(mult = c(0.03, if (show_end_labels) x_right_space else 0.05))) +
  scale_y_continuous(limits = c(0, y_max), breaks = y_breaks, expand = expansion(mult = c(0, headroom))) +
  labs(title = title, subtitle = subtitle, x = x_title, y = y_title) +
  theme_minimal(base_size = base_size, base_family = font) +
  theme(plot.background  = element_rect(fill = col_bg, colour = NA),
        panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = col_grid, linewidth = 0.3),
        axis.line        = element_line(colour = col_muted, linewidth = 0.3),
        axis.text        = element_text(colour = col_muted),
        axis.title       = element_text(colour = col_ink),
        strip.text       = element_blank(),
        panel.spacing    = unit(panel_gap, "lines"),
        plot.title       = element_text(colour = col_ink, size = base_size + 2),
        plot.subtitle    = element_text(colour = col_muted, size = base_size - 1.5),
        plot.title.position = "plot")
if (show_end_labels)
  p <- p + geom_text(data = ends, aes(y = ylab, label = lab), hjust = 0, nudge_x = end_label_nudge,
                     size = end_label_size, lineheight = 0.9, colour = col_ink, family = font)

if (interactive()) print(p)             # shows the figure in RStudio
ggsave(out_file, p, width = fig_w, height = fig_h, dpi = dpi, bg = col_bg)
message("wrote ", out_file)
