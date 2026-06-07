from collections import Counter


class ClassroomAnalyzer:
    @classmethod
    def analyze(cls, expression_list):
        total = len(expression_list)
        if total == 0:
            return {
                'total': 0,
                'stats': {},
                'ratios': {},
                'main_emotion': 'None',
                'state': '未检测到学生',
                'positive_ratio': 0,
                'neutral_ratio': 0,
                'negative_ratio': 0
            }

        stats = Counter(expression_list)
        ratios = {e: round(c / total, 2) for e, c in stats.items()}

        # 计算各类别占比
        happy = stats.get('Happy', 0)
        neutral = stats.get('Neutral', 0)
        sad = stats.get('Sad', 0)
        angry = stats.get('Angry', 0)
        surprise = stats.get('Surprise', 0)

        happy_neutral_ratio = (happy + neutral) / total
        sad_angry_ratio = (sad + angry) / total
        is_neutral_highest = (neutral >= max(stats.values())) if stats else False
        is_surprise_high = (surprise / total) >= 0.3  # 假设“较高”为≥30%

        # 按新规则判定课堂状态
        if happy_neutral_ratio >= 0.7:
            state = "课堂状态良好"
        elif sad_angry_ratio >= 0.4:
            state = "课堂状态较低或需要关注"
        elif is_neutral_highest:
            state = "课堂状态平稳"
        elif is_surprise_high:
            state = "课堂注意力波动较大"
        else:
            state = "状态平稳"  # 默认

        # 主要表情
        main_emotion = max(stats, key=stats.get) if stats else 'None'

        return {
            'total': total,
            'stats': stats,
            'ratios': ratios,
            'main_emotion': main_emotion,
            'state': state,
            'positive_ratio': round((happy + surprise) / total, 2),  # 积极: Happy+Surprise
            'neutral_ratio': round(neutral / total, 2),
            'negative_ratio': round((sad + angry) / total, 2)  # 消极: Sad+Angry
        }