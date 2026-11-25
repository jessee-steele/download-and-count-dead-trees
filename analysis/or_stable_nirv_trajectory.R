# ggplot2 version of the figure made by or_stable_nirv_trajectory.py:
# mean dead trees per hectare by NAIP year on Oregon hectares whose date-matched Landsat NIRv
# stayed within +-0.02 from 2012 to 2022, split by dead-tree change 2012 -> 2022.
#
# Input: or_stable_nirv_trajectory.csv (same folder as this script by default), one row per
#   group x year with columns group, year, hectares, mean, median, p75, p90, share_ge1,
#   share_ge50, total.
#   (std = standard deviation across hectares, needed for the second figure)
# Output beside the CSV:
#   or_stable_nirv_trajectory_ggplot.png / .pdf      all groups in one panel (means)
#   or_stable_nirv_trajectory_sd_ggplot.png / .pdf   one panel per group: mean, +-1 SD and +-0.5 SD
#                                                    bands (cut at 0 dead trees)
#   or_stable_nirv_trajectory_pct_ggplot.png / .pdf  one panel per group: median, 25th-75th and
#                                                    10th-90th percentile bands
# Needs: ggplot2 (dplyr-free on purpose; base R for data handling).
#
# Usage:  Rscript or_stable_nirv_trajectory.R [path/to/or_stable_nirv_trajectory.csv]

library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
csv  <- if (length(args) >= 1) args[1] else "or_stable_nirv_trajectory.csv"
d    <- read.csv(csv, fileEncoding = "UTF-8", check.names = FALSE)
out_dir <- dirname(normalizePath(csv))

# ---- settings to tweak ---------------------------------------------------------------
y_var <- "mean"        # any numeric column: mean, median, p75, p90, share_ge1, share_ge50, total
y_lab <- "Mean dead trees per hectare (n_trees)"

# short legend / end-label names, in plotting order (the CSV's group strings are the keys)
groups <- unique(d$group)
short  <- setNames(sub(" \\(.*$", "", groups), groups)
short[grepl("^All", groups)] <- "All"

# colours: "All" in dark ink, the three classes in distinct hues
pal <- setNames(c("#1f1f1d", "#e07b28", "#2a78d6", "#1a9e77"), groups)
lw  <- setNames(ifelse(grepl("^All", groups), 1.6, 1.0), groups)

n_all <- d$hectares[grepl("^All", d$group)][1]
title    <- "OR: dead trees on hectares with stable NIRv 2012–2022"
subtitle <- sprintf("%s hectares with date-matched NIRv change within ±0.02; lines split by dead-tree change 2012→2022",
                    format(n_all, big.mark = ","))
# ---------------------------------------------------------------------------------------

d$group <- factor(d$group, levels = groups)
d$y     <- d[[y_var]]
years   <- sort(unique(d$year))

# end-of-line labels: short name + number of hectares
ends <- d[d$year == max(years), ]
ends$lab <- sprintf("%s\n%s ha", short[as.character(ends$group)], format(ends$hectares, big.mark = ",", trim = TRUE))

# value labels on the "All" line only (the CSV has every value)
all_pts <- d[grepl("^All", d$group), ]

p <- ggplot(d, aes(year, y, colour = group, group = group)) +
  geom_line(aes(linewidth = group)) +
  geom_point(size = 2.6, stroke = 1.2, shape = 21, fill = NA, colour = "#fcfcfb") +   # white ring
  geom_point(size = 2.2) +
  geom_text(data = all_pts, aes(label = sprintf("%.1f", y)), vjust = -1.1, size = 3.1,
            colour = "#1f1f1d", show.legend = FALSE) +
  geom_text(data = ends, aes(label = lab), hjust = 0, nudge_x = 0.35, size = 3.1, lineheight = 0.9,
            colour = "#1f1f1d", show.legend = FALSE) +
  scale_colour_manual(values = pal, labels = short, guide = "none") +
  scale_linewidth_manual(values = lw, guide = "none") +
  scale_x_continuous(breaks = years, expand = expansion(mult = c(0.03, 0.30))) +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
  labs(title = title, subtitle = subtitle, x = "NAIP year", y = y_lab) +
  theme_minimal(base_size = 11) +
  theme(plot.background   = element_rect(fill = "#fcfcfb", colour = NA),
        panel.grid.minor  = element_blank(),
        panel.grid.major  = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line         = element_line(colour = "#6b6b66", linewidth = 0.3),
        axis.text         = element_text(colour = "#6b6b66"),
        plot.title        = element_text(colour = "#1f1f1d", size = 13),
        plot.subtitle     = element_text(colour = "#6b6b66", size = 9),
        plot.title.position = "plot")

png_out <- file.path(out_dir, "or_stable_nirv_trajectory_ggplot.png")
ggsave(png_out, p, width = 8, height = 5.5, dpi = 200, bg = "#fcfcfb")
ggsave(sub("\\.png$", ".pdf", png_out), p, width = 8, height = 5.5, bg = "#fcfcfb", device = cairo_pdf)
message("wrote ", png_out)

# ---- second figure: one panel per group with +-1 SD and +-0.5 SD bands --------------
if ("std" %in% names(d)) {
  d$lo1  <- pmax(d$mean - d$std, 0);     d$hi1  <- d$mean + d$std        # bands cut at 0
  d$lo05 <- pmax(d$mean - d$std / 2, 0); d$hi05 <- d$mean + d$std / 2
  strip <- setNames(ifelse(grepl("^All", groups),
                           sprintf("All\n%s ha", format(d$hectares[match(groups, d$group)], big.mark = ",", trim = TRUE)),
                           sprintf("%s\n%s ha \u00b7 %s", short, format(d$hectares[match(groups, d$group)], big.mark = ",", trim = TRUE),
                                   sub("^[^(]*", "", groups))), groups)
  p_sd <- ggplot(d, aes(year, mean, colour = group, fill = group)) +
    geom_ribbon(aes(ymin = lo1, ymax = hi1), alpha = 0.15, colour = NA) +
    geom_ribbon(aes(ymin = lo05, ymax = hi05), alpha = 0.30, colour = NA) +
    geom_line(linewidth = 1.1) +
    geom_point(size = 2.6, stroke = 1.2, shape = 21, fill = NA, colour = "#fcfcfb") +
    geom_point(size = 2.2) +
    geom_text(aes(label = sprintf("%.1f", mean)), vjust = -1.1, size = 2.9, colour = "#1f1f1d") +
    facet_wrap(~ group, nrow = 1, labeller = as_labeller(strip)) +
    scale_colour_manual(values = pal, guide = "none") +
    scale_fill_manual(values = pal, guide = "none") +
    scale_x_continuous(breaks = years, labels = ifelse(years == 2014, "", years)) +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.05))) +
    labs(title = sprintf("%s, mean \u00b1 1 SD and \u00b1 0.5 SD", title),
         subtitle = paste0(sub("; lines split", "; panels split", subtitle),
                           "; light band \u00b11 SD, dark band \u00b10.5 SD across hectares (cut at 0)"),
         x = "NAIP year", y = "Dead trees per hectare (n_trees)") +
    theme_minimal(base_size = 11) +
    theme(plot.background   = element_rect(fill = "#fcfcfb", colour = NA),
          panel.grid.minor  = element_blank(),
          panel.grid.major  = element_line(colour = "#e4e3df", linewidth = 0.3),
          axis.line         = element_line(colour = "#6b6b66", linewidth = 0.3),
          axis.text         = element_text(colour = "#6b6b66"),
          strip.text        = element_text(hjust = 0, face = "bold", colour = "#1f1f1d"),
          panel.spacing     = unit(1.2, "lines"),
          plot.title        = element_text(colour = "#1f1f1d", size = 13),
          plot.subtitle     = element_text(colour = "#6b6b66", size = 9),
          plot.title.position = "plot")
  sd_out <- file.path(out_dir, "or_stable_nirv_trajectory_sd_ggplot.png")
  ggsave(sd_out, p_sd, width = 14, height = 4.8, dpi = 200, bg = "#fcfcfb")
  ggsave(sub("\\.png$", ".pdf", sd_out), p_sd, width = 14, height = 4.8, bg = "#fcfcfb", device = cairo_pdf)
  message("wrote ", sd_out)
} else {
  message("no 'std' column in the CSV: SD figure skipped")
}

# ---- third figure: one panel per group, median with 25-75th and 10-90th percentile bands
if (exists("p_sd") && all(c("p10", "p25", "p75", "p90") %in% names(d))) {
  p_pct <- p_sd %+% d   # reuse theme, facets, scales, then swap the layers
  p_pct$layers <- NULL
  p_pct <- p_pct +
    geom_ribbon(aes(ymin = p10, ymax = p90), alpha = 0.15, colour = NA) +
    geom_ribbon(aes(ymin = p25, ymax = p75), alpha = 0.30, colour = NA) +
    geom_line(aes(y = median), linewidth = 1.1) +
    geom_point(aes(y = median), size = 2.6, stroke = 1.2, shape = 21, fill = NA, colour = "#fcfcfb") +
    geom_point(aes(y = median), size = 2.2) +
    geom_text(aes(y = median, label = sprintf("%.0f", median)), vjust = -1.1, size = 2.9, colour = "#1f1f1d") +
    labs(title = sprintf("%s, median with percentile bands", title),
         subtitle = paste0(sub("; lines split", "; panels split", subtitle),
                           "; dark band 25th\u201375th, light band 10th\u201390th percentile across hectares"))
  pct_out <- file.path(out_dir, "or_stable_nirv_trajectory_pct_ggplot.png")
  ggsave(pct_out, p_pct, width = 14, height = 4.8, dpi = 200, bg = "#fcfcfb")
  ggsave(sub("\\.png$", ".pdf", pct_out), p_pct, width = 14, height = 4.8, bg = "#fcfcfb", device = cairo_pdf)
  message("wrote ", pct_out)
} else {
  message("no p10/p25/p75/p90 columns in the CSV: percentile figure skipped")
}
