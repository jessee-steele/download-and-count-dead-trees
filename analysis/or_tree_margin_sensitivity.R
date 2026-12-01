# ggplot2: sensitivity of the dead-tree change groups (increased / stable / decreased, 2012 -> 2022) to the margin.
# Rows: NIRv change class (stable / decreased / increased); columns: dead-tree group. Lines: mean dead trees per
# hectare by NAIP year under each rule (fixed +-2, 5, 10, 20 in blues; count-dependent "noise" rule in orange);
# end labels: share of the NIRv class in that group.
# Input: or_tree_margin_sensitivity<tag>.csv from or_nirv_change_classes.py --tree_rules 2,5,10,20,model
# Output beside the CSV: <csv name>_ggplot.png. Usage: Rscript or_tree_margin_sensitivity.R [csv]
library(ggplot2)
args <- commandArgs(trailingOnly = TRUE)
csv  <- if (length(args) >= 1) args[1] else "or_tree_margin_sensitivity_forest1985_summer_m0p03.csv"
d    <- read.csv(csv, fileEncoding = "UTF-8", check.names = FALSE)
out  <- file.path(dirname(normalizePath(csv)), sub("\\.csv$", "_ggplot.png", basename(csv)))

classes <- c("Stable NIRv", "Decreased NIRv", "Increased NIRv")
d <- d[!grepl("^All", d$group), ]
d$grp <- factor(sub(" \\(.*$", "", d$group), levels = c("Dead trees increased", "Dead trees stable", "Dead trees decreased"))
fixed <- sort(unique(as.numeric(d$tree_rule[d$tree_rule != "model"])))
rule_levels <- c(paste0("±", fixed), "noise (count-dependent)")
d$rule <- factor(ifelse(d$tree_rule == "model", "noise (count-dependent)", paste0("±", d$tree_rule)), levels = rule_levels)
pal <- setNames(c(colorRampPalette(c("#c7dcf3", "#0b3d7a"))(length(fixed)), "#e07b28"), rule_levels)
vm <- d$nirv_margin[1]
rule_txt <- c("Stable NIRv" = sprintf("within ±%g", vm), "Decreased NIRv" = sprintf("< −%g", vm),
              "Increased NIRv" = sprintf("> +%g", vm))
d$cls <- factor(d$nirv_class, levels = classes, labels = paste0(classes, " (", rule_txt[classes], ")"))

tot <- aggregate(hectares ~ nirv_class + rule + year, data = d, sum)
names(tot)[4] <- "cls_tot"
d <- merge(d, tot)
d$pct <- 100 * d$hectares / d$cls_tot
ends <- d[d$year == max(d$year), ]
ends <- do.call(rbind, lapply(split(ends, list(ends$cls, ends$grp), drop = TRUE), function(e) {
  e <- e[order(e$mean), ]; rng <- diff(range(d$mean[d$cls == e$cls[1] & d$grp == e$grp[1]], na.rm = TRUE))
  e$ylab <- e$mean
  for (k in seq_len(nrow(e))[-1]) e$ylab[k] <- max(e$ylab[k], e$ylab[k - 1] + 0.09 * rng)
  e
}))
years <- sort(unique(d$year))
p <- ggplot(d, aes(year, mean, colour = rule, group = rule)) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2.0, stroke = 1, shape = 21, fill = NA, colour = "#fcfcfb") +
  geom_point(size = 1.5) +
  geom_text(data = ends, aes(y = ylab, label = sprintf("%.0f%%", pct)), hjust = 0, nudge_x = 0.5, size = 2.4,
            show.legend = FALSE) +
  facet_wrap(~ cls + grp, ncol = 3, scales = "free_y") +
  coord_cartesian(clip = "off") +
  scale_colour_manual(values = pal, name = "Dead-tree change margin") +
  scale_x_continuous(breaks = years, labels = ifelse(years == 2014, "", years), expand = expansion(mult = c(0.03, 0.15))) +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
  labs(title = "OR: sensitivity of the dead-tree change groups to the margin",
       subtitle = paste0("Peak-summer NIRv change ", sprintf("±%g", vm), "; NLCD 1985 forest ≥ 0.5; ",
                         "end labels: share of the NIRv class in that group\n",
                         "noise rule: |change| > 1.96·√2·SD(n), SD(n) from the per-hectare test-set error, n = mean of 2012 and 2022"),
       x = "NAIP year", y = "Mean dead trees per hectare") +
  theme_minimal(base_size = 9.5) +
  theme(plot.background = element_rect(fill = "#fcfcfb", colour = NA), panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line = element_line(colour = "#6b6b66", linewidth = 0.3), axis.text = element_text(colour = "#6b6b66"),
        strip.text = element_text(hjust = 0, face = "bold", colour = "#1f1f1d", size = 8.5),
        panel.spacing = unit(0.9, "lines"), legend.position = "top", legend.justification = "left",
        plot.title = element_text(colour = "#1f1f1d", size = 12), plot.subtitle = element_text(colour = "#6b6b66", size = 8),
        plot.title.position = "plot")
ggsave(out, p, width = 11, height = 9, dpi = 200, bg = "#fcfcfb")
message("wrote ", out)
