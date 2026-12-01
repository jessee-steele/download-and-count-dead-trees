# ggplot2: dead trees per hectare by NAIP year on Oregon hectares, three panels by NIRv change 2012 -> 2022
# (Stable / Decreased / Increased NIRv), lines by dead-tree change 2012 -> 2022 (All solid; increased, stable,
# decreased semi-transparent). Sister of the pooled stable-NIRv figure (or_stable_nirv_by_level.R, plot 4).
#
# Input: or_nirv_change_classes<tag>.csv from or_nirv_change_classes.py (one row per NIRv class x dead-tree
#   group x year: nirv_class, group, year, hectares, mean, std, median, p10, p25, p75, p90, nirv_band,
#   forest_min, nirv_margin, tree_margin)
# Output beside the CSV: <csv name>_ggplot.png. Needs ggplot2.
# Usage:  Rscript or_nirv_change_classes.R [path/to/or_nirv_change_classes_forest1985_summer.csv]

library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
csv  <- if (length(args) >= 1) args[1] else "or_nirv_change_classes_forest1985_summer.csv"
d    <- read.csv(csv, fileEncoding = "UTF-8", check.names = FALSE)
out  <- file.path(dirname(normalizePath(csv)), sub("\\.csv$", "_ggplot.png", basename(csv)))

# ---- settings to tweak ---------------------------------------------------------------
alpha_groups <- 0.45                       # transparency of the increased / stable / decreased lines
free_y       <- FALSE                      # TRUE: each panel gets its own y range
classes      <- c("Stable NIRv", "Decreased NIRv", "Increased NIRv")
# ---------------------------------------------------------------------------------------

groups <- unique(d$group)
short  <- setNames(sub(" \\(.*$", "", groups), groups); short[grepl("^All", groups)] <- "All"
pal    <- setNames(c("#1f1f1d", "#e07b28", "#2a78d6", "#1a9e77"), groups)
years  <- sort(unique(d$year))
vm <- d$nirv_margin[1]; tm <- d$tree_margin[1]
nirv_desc <- if (d$nirv_band[1] == "summer") "Peak-summer (Jul–Aug median)" else "Date-matched"

# panel titles: class, rule and hectare count
cl_lab <- sapply(classes, function(cl) {
  rule <- switch(cl, "Stable NIRv" = sprintf("change within ±%g", vm),
                 "Decreased NIRv" = sprintf("change < −%g", vm), "Increased NIRv" = sprintf("change > +%g", vm))
  h <- d$hectares[d$nirv_class == cl & grepl("^All", d$group)][1]
  sprintf("%s\n%s; %s ha", cl, rule, format(h, big.mark = ",", trim = TRUE))
})
d$panel <- factor(d$nirv_class, levels = classes, labels = cl_lab)
d$group <- factor(d$group, levels = groups)
d$is_all <- grepl("^All", d$group)
d$alpha  <- ifelse(d$is_all, 1, alpha_groups)

# end labels, spread within each panel so they do not overlap
ends <- d[d$year == max(years), ]
ends$lab <- sprintf("%s\n%s ha", short[as.character(ends$group)], format(ends$hectares, big.mark = ",", trim = TRUE))
gap <- max(d$mean) * 0.075
ends <- do.call(rbind, lapply(split(ends, ends$panel), function(e) {
  e <- e[order(e$mean), ]; e$ylab <- e$mean
  for (k in seq_len(nrow(e))[-1]) e$ylab[k] <- max(e$ylab[k], e$ylab[k - 1] + gap)
  e
}))

p <- ggplot(d, aes(year, mean, colour = group, group = group)) +
  geom_line(aes(linewidth = is_all, alpha = alpha)) +
  geom_point(size = 2.9, stroke = 1.3, shape = 21, fill = NA, colour = "#fcfcfb") +
  geom_point(aes(alpha = alpha), size = 2.3) +
  geom_text(data = ends, aes(y = ylab, label = lab), hjust = 0, nudge_x = 0.4, size = 2.8, lineheight = 0.9,
            colour = "#1f1f1d") +
  facet_wrap(~ panel, nrow = 1, scales = if (free_y) "free_y" else "fixed") +
  coord_cartesian(clip = "off") +
  scale_colour_manual(values = pal, guide = "none") +
  scale_alpha_identity() +
  scale_linewidth_manual(values = c(`TRUE` = 1.6, `FALSE` = 1.1), guide = "none") +
  scale_x_continuous(breaks = years, labels = ifelse(years == 2014, "", years),
                     expand = expansion(mult = c(0.03, 0.45))) +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.06))) +
  labs(title = "OR: dead trees on hectares by NIRv change 2012–2022",
       subtitle = sprintf(paste0("%s NIRv; lines split by dead-tree change 2012→2022 (±%g)",
                                 if (d$forest_min[1] > 0) "; hectares with NLCD 1985 forest ≥ %g" else "%s"),
                          nirv_desc, tm, if (d$forest_min[1] > 0) d$forest_min[1] else ""),
       x = "NAIP year", y = "Mean dead trees per hectare") +
  theme_minimal(base_size = 11) +
  theme(plot.background  = element_rect(fill = "#fcfcfb", colour = NA),
        panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line        = element_line(colour = "#6b6b66", linewidth = 0.3),
        axis.text        = element_text(colour = "#6b6b66"),
        strip.text       = element_text(hjust = 0, face = "bold", colour = "#1f1f1d"),
        panel.spacing    = unit(1.1, "lines"),
        plot.title       = element_text(colour = "#1f1f1d", size = 13),
        plot.subtitle    = element_text(colour = "#6b6b66", size = 9),
        plot.title.position = "plot")
ggsave(out, p, width = 14, height = 5, dpi = 200, bg = "#fcfcfb")
message("wrote ", out)
