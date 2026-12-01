# ggplot2: dead trees per hectare by NAIP year on Oregon hectares, three panels stacked vertically by NIRv change
# 2012 -> 2022 (Stable / Decreased / Increased NIRv), lines by dead-tree change 2012 -> 2022 (All solid; increased,
# stable, decreased semi-transparent). Sister of the pooled stable-NIRv figure (or_stable_nirv_by_level.R, plot 4).
# Line labels: hectares and share (dead-tree groups: % of their NIRv class; All: % of all hectares).
#
# Input: or_nirv_change_classes<tag>.csv from or_nirv_change_classes.py (one row per NIRv class x dead-tree
#   group x year: nirv_class, group, year, hectares, mean, std, median, p10, p25, p75, p90, nirv_band,
#   forest_min, nirv_margin, tree_margin)
# Output beside the CSV: <csv name>_ggplot.png. Needs ggplot2.
# Usage:  Rscript or_nirv_change_classes.R [path/to/or_nirv_change_classes_forest1985_summer.csv]

library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
csv  <- if (length(args) >= 1) args[1] else "or_nirv_change_classes_forest1985_summer_m0p03_tmodel.csv"
d    <- read.csv(csv, fileEncoding = "UTF-8", check.names = FALSE)
out  <- file.path(dirname(normalizePath(csv)), sub("\\.csv$", "_ggplot.png", basename(csv)))

# ---- settings to tweak ---------------------------------------------------------------
alpha_groups <- 0.45                       # transparency of the increased / stable / decreased lines
free_y       <- FALSE                      # FALSE: one y scale for all panels
fig_w <- 6; fig_h <- 10                    # inches; panels stacked vertically
header_x     <- 2017                       # x position (year) of the in-panel headers
headroom     <- 0.2                        # space above the data for the headers (share of the y range)
label_gap    <- 0.10                       # minimum spacing of end labels (share of the y range)
classes      <- c("Stable NIRv", "Decreased NIRv", "Increased NIRv")
# ---------------------------------------------------------------------------------------

groups <- unique(d$group)
short  <- setNames(sub(" \\(.*$", "", groups), groups); short[grepl("^All", groups)] <- "All"
# colours by group: All ink, increased red, stable grey, decreased blue
col_of <- function(g) ifelse(grepl("^All", g), "#1f1f1d", ifelse(grepl("increased", g), "#c8322b",
                      ifelse(grepl("decreased", g), "#2a78d6", "#8a8a85")))
pal    <- setNames(col_of(groups), groups)
years  <- sort(unique(d$year))
vm <- d$nirv_margin[1]; tm <- d$tree_margin[1]
tm_lab <- if ("tree_rule" %in% names(d) && d$tree_rule[1] == "model") "beyond the 95% noise range, count-dependent" else paste0("\u00b1", tm)
nirv_desc <- if (d$nirv_band[1] == "summer") "Peak-summer (Jul–Aug median)" else "Date-matched"

# in-panel headers: class and rule
rule <- c("Stable NIRv" = sprintf("change within ±%g", vm),
          "Decreased NIRv" = sprintf("change < −%g", vm),
          "Increased NIRv" = sprintf("change > +%g", vm))
heads <- data.frame(panel = factor(classes, levels = classes), lab = sprintf("%s (%s)", classes, rule[classes]))
d$panel <- factor(d$nirv_class, levels = classes)
d$group <- factor(d$group, levels = groups)
d$is_all <- grepl("^All", d$group)
d$alpha  <- ifelse(d$is_all, 1, alpha_groups)

# shares: dead-tree groups as % of their NIRv class; All as % of all hectares
first   <- d[d$is_all & d$year == min(years), ]
cls_tot <- setNames(first$hectares, first$nirv_class)
d$pct   <- ifelse(d$is_all, 100 * d$hectares / sum(first$hectares), 100 * d$hectares / cls_tot[d$nirv_class])

# end labels, spread within each panel so they do not overlap
ends <- d[d$year == max(years), ]
ends$lab <- sprintf("%s\n%s ha (%.0f%%)", short[as.character(ends$group)],
                    format(ends$hectares, big.mark = ",", trim = TRUE), ends$pct)
gap <- max(d$mean) * label_gap
ends <- do.call(rbind, lapply(split(ends, ends$panel), function(e) {
  e <- e[order(e$mean), ]; e$ylab <- e$mean
  for (k in seq_len(nrow(e))[-1]) e$ylab[k] <- max(e$ylab[k], e$ylab[k - 1] + gap)
  e
}))

p <- ggplot(d, aes(year, mean, colour = group, group = group)) +
  geom_line(aes(linewidth = is_all, alpha = alpha)) +
  geom_point(size = 2.6, stroke = 1.2, shape = 21, fill = NA, colour = "#fcfcfb") +
  geom_point(aes(alpha = alpha), size = 2.0) +
  geom_text(data = ends, aes(y = ylab, label = lab), hjust = 0, nudge_x = 0.4, size = 2.5, lineheight = 0.9,
            colour = "#1f1f1d") +
  geom_text(data = heads, aes(x = header_x, y = Inf, label = lab), inherit.aes = FALSE,
            hjust = 0.5, vjust = 1.4, size = 3.2, fontface = "bold", colour = "#1f1f1d") +
  facet_wrap(~ panel, ncol = 1, scales = if (free_y) "free_y" else "fixed") +
  coord_cartesian(clip = "off") +
  scale_colour_manual(values = pal, guide = "none") +
  scale_alpha_identity() +
  scale_linewidth_manual(values = c(`TRUE` = 1.5, `FALSE` = 1.0), guide = "none") +
  scale_x_continuous(breaks = years, labels = ifelse(years == 2014, "", years),
                     expand = expansion(mult = c(0.03, 0.5))) +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, headroom))) +
  labs(title = "OR: dead trees on hectares by NIRv change 2012–2022",
       subtitle = paste0(nirv_desc, " NIRv",
                         if (d$forest_min[1] > 0) sprintf("; hectares with NLCD 1985 forest ≥ %g", d$forest_min[1]) else "",
                         "\nLines: dead-tree change 2012→2022 (", tm_lab, ")",
                         "\nLabels: hectares (% of panel; All: % of all hectares)"),
       x = "NAIP year", y = "Mean dead trees per hectare") +
  theme_minimal(base_size = 10) +
  theme(plot.background  = element_rect(fill = "#fcfcfb", colour = NA),
        panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line        = element_line(colour = "#6b6b66", linewidth = 0.3),
        axis.text        = element_text(colour = "#6b6b66"),
        strip.text       = element_blank(),
        panel.spacing    = unit(0.9, "lines"),
        plot.title       = element_text(colour = "#1f1f1d", size = 12),
        plot.subtitle    = element_text(colour = "#6b6b66", size = 8.5),
        plot.title.position = "plot")
ggsave(out, p, width = fig_w, height = fig_h, dpi = 200, bg = "#fcfcfb")
message("wrote ", out)
