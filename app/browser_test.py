import asyncio
from playwright.async_api import async_playwright


async def main():

    async with async_playwright() as p:

        browser = await p.chromium.launch(
            headless=False
        )

        page = await browser.new_page()

        try:
            response = await page.goto(
                "https://www.postman.com",
                wait_until="domcontentloaded",
                timeout=60000
            )

            await page.wait_for_timeout(3000)

            print("Status Code:", response.status if response else "No response")

            print("Website Title:", await page.title())

            print("Final URL:", page.url)

            content = await page.locator("body").inner_text()

            print("\nWebsite Content:")
            print(content[:1500])

        except Exception as error:
            print("Error occurred:", error)

        finally:
            await browser.close()


if __name__ == "__main__":
    asyncio.run(main())