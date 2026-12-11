import pygame

from .game import GRID_SIZE

WIDTH, HEIGHT = 600, 600
DOT_RADIUS = 10
LINE_WIDTH = 10
MARGIN = 100
SPACING = (WIDTH - 2 * MARGIN) // GRID_SIZE

BG_COLOR = (255, 255, 255)
BUTTON_COLOR = (100, 100, 100)
BUTTON_HOVER = (150, 150, 150)
BUTTON_TEXT_COLOR = (255, 255, 255)
DOT_COLOR = (200, 200, 200)
PLAYER_COLORS = [(200, 0, 0), (0, 0, 200)]
PLAYER_BOXES = [(255, 150, 150), (150, 150, 255)]


class Renderer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Dots and Boxes")

    def run_menu(self):
        clock = pygame.time.Clock()
        title_font = pygame.font.Font(None, 72)
        btn_font = pygame.font.Font(None, 48)

        btn_width, btn_height = 300, 70
        btn_x = WIDTH // 2 - btn_width // 2
        spacing_between = 20
        total_height = btn_height * 4 + spacing_between * 3
        start_y = HEIGHT // 2 - total_height // 2

        rect_1_v_1 = pygame.Rect(btn_x, start_y, btn_width, btn_height)
        rect_1_v_bot = pygame.Rect(btn_x, start_y + btn_height + spacing_between, btn_width, btn_height)
        rect_bot_vs_vlm = pygame.Rect(btn_x, start_y + 2 * (btn_height + spacing_between), btn_width, btn_height)
        rect_exit = pygame.Rect(btn_x, start_y + 3 * (btn_height + spacing_between), btn_width, btn_height)

        title_surf = title_font.render("Dots and Boxes", True, (0, 0, 0))
        title_pos = (WIDTH // 2 - title_surf.get_width() // 2, 80)

        text_1v1 = btn_font.render("1 vs 1", True, BUTTON_TEXT_COLOR)
        text_1_v_bot = btn_font.render("1 vs Bot", True, BUTTON_TEXT_COLOR)
        text_bot_vs_vlm = btn_font.render("Bot vs VLM", True, BUTTON_TEXT_COLOR)
        text_exit = btn_font.render("Exit", True, BUTTON_TEXT_COLOR)

        text_1v1_rect = text_1v1.get_rect(center=rect_1_v_1.center)
        text_1_v_bot_rect = text_1_v_bot.get_rect(center=rect_1_v_bot.center)
        text_bot_vs_vlm_rect = text_bot_vs_vlm.get_rect(center=rect_bot_vs_vlm.center)
        text_exit_rect = text_exit.get_rect(center=rect_exit.center)

        while True:
            mouse_pos = pygame.mouse.get_pos()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if rect_1_v_1.collidepoint(event.pos):
                        return "1v1"
                    if rect_1_v_bot.collidepoint(event.pos):
                        return "1vBot"
                    if rect_bot_vs_vlm.collidepoint(event.pos):
                        return "BotvVLM"
                    if rect_exit.collidepoint(event.pos):
                        return None

            self.screen.fill(BG_COLOR)
            self.screen.blit(title_surf, title_pos)

            pygame.draw.rect(
                self.screen,
                BUTTON_HOVER if rect_1_v_1.collidepoint(mouse_pos) else BUTTON_COLOR,
                rect_1_v_1,
            )
            pygame.draw.rect(
                self.screen,
                BUTTON_HOVER if rect_1_v_bot.collidepoint(mouse_pos) else BUTTON_COLOR,
                rect_1_v_bot,
            )
            pygame.draw.rect(
                self.screen,
                BUTTON_HOVER if rect_bot_vs_vlm.collidepoint(mouse_pos) else BUTTON_COLOR,
                rect_bot_vs_vlm,
            )
            pygame.draw.rect(
                self.screen,
                BUTTON_HOVER if rect_exit.collidepoint(mouse_pos) else BUTTON_COLOR,
                rect_exit,
            )

            self.screen.blit(text_1v1, text_1v1_rect.topleft)
            self.screen.blit(text_1_v_bot, text_1_v_bot_rect.topleft)
            self.screen.blit(text_bot_vs_vlm, text_bot_vs_vlm_rect.topleft)
            self.screen.blit(text_exit, text_exit_rect.topleft)

            pygame.display.flip()
            clock.tick(60)

    def draw(self, game):
        self.screen.fill(BG_COLOR)
        font = pygame.font.Font(None, 36)

        for i in range(game.grid_size):
            for j in range(game.grid_size):
                if game.boxes[i][j] is not None:
                    x = MARGIN + j * SPACING
                    y = MARGIN + i * SPACING
                    pygame.draw.rect(self.screen, PLAYER_BOXES[game.boxes[i][j]], (x, y, SPACING, SPACING))

        for i in range(game.grid_size + 1):
            for j in range(game.grid_size):
                player = game.horizontal_lines[i][j]
                if player is not None:
                    x1 = MARGIN + j * SPACING
                    y1 = MARGIN + i * SPACING
                    pygame.draw.line(
                        self.screen,
                        PLAYER_COLORS[player],
                        (x1, y1),
                        (x1 + SPACING, y1),
                        LINE_WIDTH,
                    )

        for i in range(game.grid_size):
            for j in range(game.grid_size + 1):
                player = game.vertical_lines[i][j]
                if player is not None:
                    x1 = MARGIN + j * SPACING
                    y1 = MARGIN + i * SPACING
                    pygame.draw.line(
                        self.screen,
                        PLAYER_COLORS[player],
                        (x1, y1),
                        (x1, y1 + SPACING),
                        LINE_WIDTH,
                    )

        for i in range(game.grid_size + 1):
            for j in range(game.grid_size + 1):
                x = MARGIN + j * SPACING
                y = MARGIN + i * SPACING
                pygame.draw.circle(self.screen, DOT_COLOR, (x, y), DOT_RADIUS)

        score_text = f"Red: {game.scores[0]}   Blue: {game.scores[1]}"
        text_surface = font.render(score_text, True, (0, 0, 0))
        self.screen.blit(text_surface, text_surface.get_rect(centerx=WIDTH // 2, top=20))

        turn_text = f"{'Red' if game.current_player == 0 else 'Blue'}'s Turn"
        turn_color = PLAYER_COLORS[game.current_player]
        turn_surface = font.render(turn_text, True, turn_color)
        self.screen.blit(turn_surface, turn_surface.get_rect(centerx=WIDTH // 2, top=55))

        pygame.display.flip()

    def get_line_clicked(self, game, pos):
        x, y = pos
        for i in range(game.grid_size + 1):
            for j in range(game.grid_size):
                x1 = MARGIN + j * SPACING
                y1 = MARGIN + i * SPACING
                if abs(y - y1) < 10 and x1 < x < x1 + SPACING and game.horizontal_lines[i][j] is None:
                    return ("h", i, j)
        for i in range(game.grid_size):
            for j in range(game.grid_size + 1):
                x1 = MARGIN + j * SPACING
                y1 = MARGIN + i * SPACING
                if abs(x - x1) < 10 and y1 < y < y1 + SPACING and game.vertical_lines[i][j] is None:
                    return ("v", i, j)
        return None
