import type { Site, SocialObjects } from "./types";

export const SITE: Site = {
  website: "https://www.darinkishore.com",
  author: "Darin Kishore",
  authorShort: "Darin",
  desc: "Thoughts on AI engineering, building reliable systems, and human-AI collaboration",
  title: "Darin Kishore",
  ogImage: "og.png",
  lightAndDarkMode: true,
  profile: "https://www.darinkishore.com/about/",
  postPerIndex: 4,
  postPerPage: 5,
  scheduledPostMargin: 15 * 60 * 1000,
  showArchives: true,
};

export const LOCALE = {
  lang: "en", // html lang code. Set this empty and default will be "en"
  langTag: ["en-US"], // BCP 47 Language Tags. Set this empty [] to use the environment default
} as const;

export const LOGO_IMAGE = {
  enable: false, // set to false to use text logo instead of image
  svg: false,
  width: 75,
  height: 35,
};

// Keep only the social media you actually use
export const SOCIALS: SocialObjects = [
  {
    name: "Github",
    href: "https://github.com/darinkishore",
    linkTitle: `${SITE.title} on Github`,
    active: true,
  },
  {
    name: "Twitter",
    href: "https://x.com/dronathon",
    linkTitle: `${SITE.title} on Twitter`,
    active: true,
  },
  {
    name: "LinkedIn",
    href: "https://linkedin.com/in/darin-kishore-a65576a1",
    linkTitle: `${SITE.title} on LinkedIn`,
    active: true,
  },
  {
    name: "Mail",
    href: "mailto:darinkishore@protonmail.com",
    linkTitle: `Send an email to ${SITE.title}`,
    active: true,
  }
];
