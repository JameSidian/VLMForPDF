"""
Spatial Relationship Detection Module

Links text elements to geometric elements (lines, shapes) to understand
what text refers to what geometry in technical drawings.
"""

import math
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class SpatialRelationship:
    """Represents a spatial relationship between text and geometry"""
    text_id: str
    text_content: str
    text_bbox: List[float]
    geometry_id: str
    geometry_type: str
    relationship_type: str  # 'dimension', 'label', 'annotation', 'note'
    distance: float
    confidence: float

class SpatialRelationshipDetector:
    """Detects and classifies spatial relationships between text and geometry"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.distance_tolerance = self.config.get('distance_tolerance', 25.0)
        self.dimension_tolerance = self.config.get('dimension_tolerance', 30.0)
        self.label_tolerance = self.config.get('label_tolerance', 15.0)
    
    def detect_relationships(self, text_elements: List[Dict], 
                           vector_elements: Dict[str, List]) -> List[SpatialRelationship]:
        """
        Detect all spatial relationships between text and geometry.
        
        Args:
            text_elements: List of text blocks with id, text, bbox
            vector_elements: Dict with 'lines', 'arcs', 'rectangles', 'circles'
        
        Returns:
            List of SpatialRelationship objects
        """
        relationships = []
        
        for text in text_elements:
            text_center = self._get_bbox_center(text['bbox'])
            text_content = text.get('text', '').strip()
            
            if not text_content:
                continue
            
            # Find nearby lines
            for line in vector_elements.get('lines', []):
                distance = self._distance_to_line(text_center, line)
                if distance < self.distance_tolerance:
                    rel_type, confidence = self._classify_text_line_relationship(
                        text_content, line, distance
                    )
                    relationships.append(SpatialRelationship(
                        text_id=text['id'],
                        text_content=text_content,
                        text_bbox=text['bbox'],
                        geometry_id=line['id'],
                        geometry_type='line',
                        relationship_type=rel_type,
                        distance=distance,
                        confidence=confidence
                    ))
            
            # Find nearby rectangles
            for rect in vector_elements.get('rectangles', []):
                distance = self._distance_to_bbox(text_center, rect.get('bbox', []))
                if distance < self.label_tolerance:
                    rel_type, confidence = self._classify_text_shape_relationship(
                        text_content, 'rectangle', distance
                    )
                    relationships.append(SpatialRelationship(
                        text_id=text['id'],
                        text_content=text_content,
                        text_bbox=text['bbox'],
                        geometry_id=rect['id'],
                        geometry_type='rectangle',
                        relationship_type=rel_type,
                        distance=distance,
                        confidence=confidence
                    ))
            
            # Find nearby circles
            for circle in vector_elements.get('circles', []):
                distance = self._distance_to_point(text_center, 
                                                   {'x': circle.get('cx', 0), 
                                                    'y': circle.get('cy', 0)})
                if distance < self.label_tolerance:
                    rel_type, confidence = self._classify_text_shape_relationship(
                        text_content, 'circle', distance
                    )
                    relationships.append(SpatialRelationship(
                        text_id=text['id'],
                        text_content=text_content,
                        text_bbox=text['bbox'],
                        geometry_id=circle['id'],
                        geometry_type='circle',
                        relationship_type=rel_type,
                        distance=distance,
                        confidence=confidence
                    ))
            
            # Find nearby arcs
            for arc in vector_elements.get('arcs', []):
                arc_bbox = arc.get('bbox')
                if arc_bbox:
                    distance = self._distance_to_bbox(text_center, arc_bbox)
                    if distance < self.distance_tolerance:
                        rel_type, confidence = self._classify_text_shape_relationship(
                            text_content, 'arc', distance
                        )
                        relationships.append(SpatialRelationship(
                            text_id=text['id'],
                            text_content=text_content,
                            text_bbox=text['bbox'],
                            geometry_id=arc['id'],
                            geometry_type='arc',
                            relationship_type=rel_type,
                            distance=distance,
                            confidence=confidence
                        ))
        
        return relationships
    
    def _classify_text_line_relationship(self, text: str, line: Dict, 
                                        distance: float) -> Tuple[str, float]:
        """Classify relationship between text and line"""
        # Dimension pattern
        if re.search(r'\d+[\'\"]', text) or re.search(r'\d+\s*mm|\d+\s*cm|\d+\s*m', text):
            confidence = 1.0 - (distance / self.dimension_tolerance)
            return 'dimension', max(0.0, min(1.0, confidence))
        
        # Leader/annotation pattern
        leader_keywords = ['SEE', 'REF', 'NOTE', 'DETAIL', 'TYP', 'SIMILAR']
        if any(kw in text.upper() for kw in leader_keywords):
            confidence = 1.0 - (distance / self.distance_tolerance)
            return 'annotation', max(0.0, min(1.0, confidence))
        
        # Label pattern
        label_keywords = ['WALL', 'BEAM', 'COLUMN', 'SLAB', 'FOOTING', 'FOUNDATION']
        if any(kw in text.upper() for kw in label_keywords):
            confidence = 1.0 - (distance / self.label_tolerance)
            return 'label', max(0.0, min(1.0, confidence))
        
        # Default: unknown but close
        confidence = 1.0 - (distance / self.distance_tolerance)
        return 'unknown', max(0.0, min(1.0, confidence * 0.5))
    
    def _classify_text_shape_relationship(self, text: str, shape_type: str,
                                         distance: float) -> Tuple[str, float]:
        """Classify relationship between text and shape"""
        # Label pattern (common for shapes)
        label_keywords = ['WALL', 'BEAM', 'COLUMN', 'SLAB', 'ROOM', 'SPACE', 
                         'FOOTING', 'FOUNDATION', 'OPENING', 'DOOR', 'WINDOW']
        if any(kw in text.upper() for kw in label_keywords):
            confidence = 1.0 - (distance / self.label_tolerance)
            return 'label', max(0.0, min(1.0, confidence))
        
        # Dimension for shape
        if re.search(r'\d+[\'\"]', text):
            confidence = 1.0 - (distance / self.dimension_tolerance)
            return 'dimension', max(0.0, min(1.0, confidence))
        
        # Default
        confidence = 1.0 - (distance / self.label_tolerance)
        return 'label', max(0.0, min(1.0, confidence * 0.7))
    
    def _get_bbox_center(self, bbox: List[float]) -> Dict[str, float]:
        """Get center point of bounding box"""
        if len(bbox) < 4:
            return {'x': 0, 'y': 0}
        return {
            'x': (bbox[0] + bbox[2]) / 2,
            'y': (bbox[1] + bbox[3]) / 2
        }
    
    def _distance_to_line(self, point: Dict[str, float], line: Dict) -> float:
        """Calculate distance from point to line segment"""
        p1 = line.get('p1', [0, 0])
        p2 = line.get('p2', [0, 0])
        
        px, py = point['x'], point['y']
        x1, y1 = p1[0], p1[1]
        x2, y2 = p2[0], p2[1]
        
        # Vector from p1 to p2
        dx, dy = x2 - x1, y2 - y1
        # Vector from p1 to point
        dx2, dy2 = px - x1, py - y1
        
        # Project point onto line
        dot = dx * dx2 + dy * dy2
        len_sq = dx * dx + dy * dy
        
        if len_sq == 0:
            return math.sqrt((px - x1)**2 + (py - y1)**2)
        
        # Parameter t: position along line (0 to 1)
        param = max(0, min(1, dot / len_sq))
        
        # Closest point on line
        closest_x = x1 + param * dx
        closest_y = y1 + param * dy
        
        return math.sqrt((px - closest_x)**2 + (py - closest_y)**2)
    
    def _distance_to_bbox(self, point: Dict[str, float], bbox: List[float]) -> float:
        """Calculate distance from point to bounding box (or its edge)"""
        if len(bbox) < 4:
            return float('inf')
        
        px, py = point['x'], point['y']
        x0, y0, x1, y1 = bbox[0], bbox[1], bbox[2], bbox[3]
        
        # Point inside bbox
        if x0 <= px <= x1 and y0 <= py <= y1:
            return 0.0
        
        # Find closest edge
        dx = max(x0 - px, 0, px - x1)
        dy = max(y0 - py, 0, py - y1)
        
        return math.sqrt(dx**2 + dy**2)
    
    def _distance_to_point(self, p1: Dict[str, float], p2: Dict[str, float]) -> float:
        """Calculate Euclidean distance between two points"""
        return math.sqrt((p1['x'] - p2['x'])**2 + (p1['y'] - p2['y'])**2)
    
    def build_relationship_context(self, relationships: List[SpatialRelationship],
                                  max_relationships: int = 30) -> str:
        """
        Build text description of relationships for LLM context.
        
        Args:
            relationships: List of detected relationships
            max_relationships: Maximum number to include (to avoid token bloat)
        
        Returns:
            Formatted string describing relationships
        """
        # Sort by confidence and distance
        sorted_rels = sorted(relationships, 
                           key=lambda r: (r.confidence, -r.distance), 
                           reverse=True)
        
        # Take top N
        top_rels = sorted_rels[:max_relationships]
        
        context_lines = ["SPATIAL RELATIONSHIPS (Text ↔ Geometry):"]
        
        for rel in top_rels:
            context_lines.append(
                f"- Text '{rel.text_content}' ({rel.text_id}) "
                f"→ {rel.relationship_type} → "
                f"{rel.geometry_type} {rel.geometry_id} "
                f"[distance: {rel.distance:.1f}px, confidence: {rel.confidence:.2f}]"
            )
        
        context_lines.append(
            f"\nUse these relationships to understand which text describes which geometry elements."
        )
        
        return "\n".join(context_lines)
    
    def group_related_elements(self, relationships: List[SpatialRelationship],
                              text_elements: List[Dict],
                              vector_elements: Dict[str, List]) -> List[Dict]:
        """
        Group related elements together (e.g., all elements of a room).
        
        Returns:
            List of element groups with metadata
        """
        groups = []
        
        # Group by geometry element - find all text referring to same geometry
        geometry_map = {}
        for rel in relationships:
            key = f"{rel.geometry_type}:{rel.geometry_id}"
            if key not in geometry_map:
                geometry_map[key] = []
            geometry_map[key].append(rel)
        
        for geo_key, rels in geometry_map.items():
            if len(rels) >= 1:  # At least one text element
                groups.append({
                    'geometry_id': rels[0].geometry_id,
                    'geometry_type': rels[0].geometry_type,
                    'related_text': [
                        {'id': r.text_id, 'content': r.text_content, 
                         'relationship': r.relationship_type}
                        for r in rels
                    ],
                    'confidence': sum(r.confidence for r in rels) / len(rels)
                })
        
        return groups


